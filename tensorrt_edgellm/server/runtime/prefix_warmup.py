# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Idle-time prefix warm-up for the context cache.

Requests that open with the same system messages, tools and adapter share a
prompt prefix. After ``min_requests`` such requests the prefix's token ids are
derived (never from a user turn: they are the common prefix of two renders
that differ only in a synthetic user message) and persisted, so a restarted
server computes them into the context cache before the first client asks.
The computation runs as prefill-only completion requests, one chunk at a
time, and only while no client request is running or waiting.
"""

import asyncio
import hashlib
import itertools
import json
import logging
import os
import time
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from ..config import PrefixWarmupConfig

logger = logging.getLogger("edgellm.server.warmup")

#: Tokens per context-cache page (kTOKENS_PER_PAGE in cpp/common/pagedKvTypes.h).
PAGE_TOKENS = 128
STATE_FILE = "prefix-warmup.json"
_STATE_VERSION = 1
_PROBES = ("a", "b")
_MAX_CANDIDATES = 64
_IDLE_POLL_SECONDS = 0.05
#: Restarts of one prefix's warm-up after the cache lost pages between its requests.
_MAX_RESTARTS = 3

#: Outcomes ``PrefixWarmup.wait_warmed`` reports.
WARMED = "warmed"
FAILED = "failed"
DROPPED = "dropped"


@dataclass(frozen=True)
class ExactChunk:
    """Native exact chunked prefill of one warm-up request
    (``exact_chunk_prefix_tokens`` and friends on the native request)."""

    prefix_tokens: int
    prefix_id: int
    #: The prefix's last request, after which its FP16 history is freed.
    release: bool


@dataclass(frozen=True)
class PrefixTemplate:
    """The parts of a request that decide its shared prefix."""

    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]]
    tool_choice: Any
    parallel_tool_calls: Optional[bool]
    enable_thinking: bool
    reasoning_effort: str
    lora_name: str

    def key(self) -> str:
        material = json.dumps(
            {
                "messages": self.messages,
                "tools": self.tools,
                "tool_choice": self.tool_choice,
                "parallel_tool_calls": self.parallel_tool_calls,
                "enable_thinking": self.enable_thinking,
                "reasoning_effort": self.reasoning_effort,
                "lora_name": self.lora_name,
            },
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _text_content(content: Any) -> bool:
    if isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(part, dict) and part.get("type") == "text"
        for part in content)


def prefix_template(messages: Sequence[Dict[str, Any]], tool_config: Any,
                    params: Any) -> Optional[PrefixTemplate]:
    """The leading system/developer messages, tools and adapter of a request.

    None when the request has no such prefix, or the prefix carries media.
    """
    lead = []
    for message in messages:
        if message.get("role") not in ("system", "developer"):
            break
        if not _text_content(message.get("content")):
            return None
        entry = {"role": message["role"], "content": message["content"]}
        # The chat template sees a message's name.
        if message.get("name") is not None:
            entry["name"] = message["name"]
        lead.append(entry)
    tools = list(tool_config.tools) if tool_config.tools else None
    if not lead and not tools:
        return None
    return PrefixTemplate(
        messages=lead,
        tools=tools,
        tool_choice=({
            "type": "function",
            "function": {
                "name": tool_config.forced_name
            }
        } if getattr(tool_config, "forced_name", None) else
                     tool_config.tool_choice),
        parallel_tool_calls=getattr(tool_config, "parallel_tool_calls", None),
        enable_thinking=bool(params.enable_thinking),
        reasoning_effort=params.reasoning_effort or "",
        lora_name=params.lora_name or "",
    )


_DEPLOYMENT_FILES = frozenset(
    ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
     "chat_template.jinja", "chat_template.json", "config.json",
     "base_config.json"))


def deployment_fingerprint(model_dir: str) -> str:
    """Digest of the files that decide how a prompt is tokenized."""
    digest = hashlib.sha256()
    for root, dirs, files in os.walk(model_dir):
        dirs.sort()
        for name in sorted(files):
            if name not in _DEPLOYMENT_FILES:
                continue
            path = os.path.join(root, name)
            digest.update(os.path.relpath(path, model_dir).encode("utf-8"))
            try:
                with open(path, "rb") as file:
                    digest.update(hashlib.sha256(file.read()).digest())
            except OSError:
                continue
    return digest.hexdigest()


def common_prefix(first: Sequence[int], second: Sequence[int]) -> List[int]:
    length = 0
    for left, right in zip(first, second):
        if left != right:
            break
        length += 1
    return list(first[:length])


def chunk_ends(token_count: int,
               chunk_pages: int,
               partial: bool = False) -> List[int]:
    """Prompt lengths of the warm-up requests for a prefix.

    Every request but the last ends on a page boundary; the last sends the
    whole prefix, so every full page is published by the time it finishes.
    A prefix shorter than a page is warmed only when ``partial``: the cache
    restores a prompt at its exact length (hybrid and recurrent models).
    """
    pages = token_count // PAGE_TOKENS
    if pages == 0:
        return [token_count] if partial and token_count > 0 else []
    if chunk_pages <= 0:
        return [token_count]
    ends = list(
        range(chunk_pages * PAGE_TOKENS, pages * PAGE_TOKENS,
              chunk_pages * PAGE_TOKENS))
    ends.append(token_count)
    return ends


class _Dropped(Exception):
    """The prefix left the warm-up list while its requests were running."""


class CacheReclaimed(Exception):
    """Raised by ``run_chunk`` instead of running a request when the context
    cache reclaimed pages since the counter it was given."""


class CachePublicationLost(Exception):
    """Raised by ``run_chunk`` after a request that found the previous
    request's pages gone although nothing was reclaimed in between: the cache
    does not keep warm-up publications, and chunks cannot be bounded."""


@dataclass
class _Prefix:
    key: str
    lora_name: str
    hits: int
    last_used: float
    token_ids: Optional[List[int]] = None
    template: Optional[PrefixTemplate] = None
    warmed: bool = False
    failed: bool = False
    # Restored with ids only and warmed with them; rendered again once a request supplies the template.
    recheck: bool = False


@dataclass
class WarmupStatus:
    state: str = "idle"
    prefixes: int = 0
    warmed_prefixes: int = 0
    tokens_warmed: int = 0
    chunks: int = 0
    longest_request_s: Optional[float] = None
    last_duration_s: Optional[float] = None
    last_error: Optional[str] = None
    candidates: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)


class PrefixWarmup:
    """Learns shared prefixes and computes them into the cache when idle.

    ``ids_for`` maps a template and a synthetic user message to prompt token
    ids; ``run_chunk`` executes one prefill-only request for the given ids and
    adapter, pinning its published prefix when asked, and computing it as an
    exact chunk when given one. ``busy`` reports a client request running or
    waiting. All three run on the event loop.

    ``run_chunk`` returns the context cache's count of evicted records and
    reclaimed pages after its request, or None when it has none. Given that
    count from the previous request, it raises CacheReclaimed instead of
    running when the count changed: earlier requests' pages may be gone, and
    the prefix starts over so that no request computes more than one chunk.
    It reads both counts while no client request can run. It raises
    CachePublicationLost after a request that reused less than the given
    number of cached tokens, less one page: the previous request's
    publication was not kept, and the warm-up of that prefix fails. ``release_exact`` frees the
    history of exact chunks when a prefix's requests stop before its last.
    ``exact_chunks`` computes the requests of a prefix in several chunks as
    one prefill would; ``partial_prefixes`` warms prefixes shorter than a
    page.
    """

    def __init__(
        self,
        config: PrefixWarmupConfig,
        *,
        ids_for: Callable[[PrefixTemplate, str], Awaitable[List[int]]],
        run_chunk: Callable[..., Awaitable[Optional[int]]],
        busy: Callable[[], bool],
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        deployment: str = "",
        release_exact: Optional[Callable[[], Awaitable[None]]] = None,
        exact_chunks: bool = False,
        partial_prefixes: bool = False,
    ) -> None:
        self._config = config
        self._ids_for = ids_for
        self._run_chunk = run_chunk
        self._busy = busy
        self._release_exact = release_exact
        self._exact_chunks = exact_chunks
        self._partial_prefixes = partial_prefixes
        self._exact_ids = itertools.count(1)
        self._clock = clock
        self._wall_clock = wall_clock
        self._deployment = deployment
        self._prefixes: Dict[str, _Prefix] = {}
        self._candidates: Dict[str, _Prefix] = {}
        self._status = WarmupStatus()
        self._wake: Optional[asyncio.Event] = None
        self._waiters: Dict[str, List[asyncio.Future]] = {}
        self._last_activity = float("-inf")
        self._dirty = False
        self._task: Optional[asyncio.Task] = None
        self._warming = False

    @property
    def state_path(self) -> str:
        return os.path.join(self._config.state_dir, STATE_FILE)

    # -- persistence -----------------------------------------------------

    def load(self) -> None:
        """Read persisted prefixes; a missing or unreadable file starts empty."""
        if not self._config.enabled:
            return
        try:
            with open(self.state_path, encoding="utf-8") as file:
                state = json.load(file)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            self._status.last_error = f"state file unreadable: {exc}"
            logger.warning("Prefix warm-up state %s unreadable: %s",
                           self.state_path, exc)
            return
        if not isinstance(state,
                          dict) or state.get("version") != _STATE_VERSION:
            self._status.last_error = "state file version not supported"
            return
        if state.get("deployment") != self._deployment:
            # Token ids from another tokenizer or chat template would warm and pin prefixes no request matches.
            self._status.last_error = (
                "state file is from another model, tokenizer or chat "
                "template; ignored")
            logger.warning("Prefix warm-up state %s ignored: %s",
                           self.state_path, self._status.last_error)
            self._dirty = True
            return
        for entry in state.get("prefixes", [])[:self._config.max_prefixes]:
            try:
                prefix = _Prefix(
                    key=str(entry["key"]),
                    lora_name=str(entry.get("lora_name", "")),
                    hits=int(entry.get("hits", 0)),
                    last_used=float(entry.get("last_used", 0.0)),
                    token_ids=[int(token) for token in entry["token_ids"]],
                )
            except (KeyError, TypeError, ValueError):
                continue
            self._prefixes[prefix.key] = prefix
        self._refresh_status()

    def save(self) -> None:
        if not self._config.enabled or not self._dirty:
            return
        entries = [{
            "key": prefix.key,
            "lora_name": prefix.lora_name,
            "hits": prefix.hits,
            "last_used": prefix.last_used,
            "token_ids": prefix.token_ids,
        } for prefix in self._ordered() if prefix.token_ids is not None]
        # The token ids decode to the prompts' system text: owner-only access.
        os.makedirs(self._config.state_dir, mode=0o700, exist_ok=True)
        temporary = self.state_path + ".tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                             0o600)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(
                {
                    "version": _STATE_VERSION,
                    "deployment": self._deployment,
                    "prefixes": entries
                }, file)
        os.replace(temporary, self.state_path)
        self._dirty = False

    # -- learning --------------------------------------------------------

    def note_activity(self) -> None:
        """Record that a client request started or finished."""
        self._last_activity = self._clock()

    def observe(self, template: Optional[PrefixTemplate]) -> None:
        """Count one client request with this prefix."""
        self.note_activity()
        if template is None:
            return
        key = template.key()
        now = self._wall_clock()
        known = self._prefixes.get(key)
        if known is not None:
            known.hits += 1
            known.last_used = now
            if known.template is None:
                known.template = template
                if known.warmed:
                    known.warmed = False
                    known.recheck = True
                    self._signal()
            self._dirty = True
            return
        candidate = self._candidates.get(key)
        if candidate is None:
            if len(self._candidates) >= _MAX_CANDIDATES:
                oldest = min(self._candidates.values(),
                             key=lambda item: item.last_used)
                del self._candidates[oldest.key]
            candidate = _Prefix(key=key,
                                lora_name=template.lora_name,
                                hits=0,
                                last_used=now,
                                template=template)
            self._candidates[key] = candidate
        candidate.hits += 1
        candidate.last_used = now
        if candidate.hits >= self._config.min_requests:
            self._promote(candidate)
        self._refresh_status()

    def request(self, template: PrefixTemplate) -> str:
        """Queue a prefix for warm-up regardless of how often it was seen."""
        key = template.key()
        prefix = self._prefixes.get(key) or self._candidates.get(key)
        if prefix is None:
            prefix = _Prefix(key=key,
                             lora_name=template.lora_name,
                             hits=0,
                             last_used=self._wall_clock(),
                             template=template)
        prefix.template = prefix.template or template
        prefix.last_used = self._wall_clock()
        prefix.warmed = False
        prefix.failed = False
        self._promote(prefix)
        self._refresh_status()
        return key

    def _promote(self, prefix: _Prefix) -> None:
        self._candidates.pop(prefix.key, None)
        self._prefixes[prefix.key] = prefix
        kept = self._ordered()[:self._config.max_prefixes]
        for dropped in set(self._prefixes) - {item.key for item in kept}:
            del self._prefixes[dropped]
            self._release_waiters(dropped, DROPPED)
        self._dirty = True
        self._signal()

    def _ordered(self) -> List[_Prefix]:
        return sorted(self._prefixes.values(),
                      key=lambda item: item.last_used,
                      reverse=True)

    # -- scheduling ------------------------------------------------------

    def start(self) -> None:
        if self._task is None:
            self._wake = asyncio.Event()
            self._signal()
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        for waiters in self._waiters.values():
            for waiter in waiters:
                if not waiter.done():
                    waiter.cancel()
        self._waiters.clear()
        try:
            self.save()
        except OSError as exc:
            logger.warning("Prefix warm-up state not saved: %s", exc)

    async def wait_warmed(self, key: str) -> str:
        """Wait until the prefix is warmed, fails or is dropped; returns
        WARMED, FAILED or DROPPED."""
        prefix = self._prefixes.get(key)
        if prefix is None:
            return DROPPED
        if prefix.warmed:
            return WARMED
        if prefix.failed:
            return FAILED
        future = asyncio.get_running_loop().create_future()
        waiters = self._waiters.setdefault(key, [])
        waiters.append(future)
        try:
            return await future
        finally:
            if future in waiters:
                waiters.remove(future)
            if not waiters and self._waiters.get(key) is waiters:
                del self._waiters[key]

    def _signal(self) -> None:
        if self._wake is not None:
            self._wake.set()

    def _next(self) -> Optional[_Prefix]:
        # Least recently used first: each warm-up leaves its prefix the most recent in the cache, so the most used
        # prefix ends up the last to lose its pin when the pinned page limit is exceeded.
        for prefix in reversed(self._ordered()):
            if prefix.warmed or prefix.failed:
                continue
            if prefix.token_ids is None and prefix.template is None:
                continue
            return prefix
        return None

    def _retained(self, prefix: _Prefix) -> bool:
        return self._prefixes.get(prefix.key) is prefix

    def _idle(self) -> bool:
        if self._busy():
            self._last_activity = self._clock()
            return False
        return (self._clock() - self._last_activity
                >= self._config.idle_seconds)

    async def _wait_idle(self) -> None:
        while not self._idle():
            await asyncio.sleep(_IDLE_POLL_SECONDS)

    async def _run(self) -> None:
        while True:
            prefix = self._next()
            if prefix is None:
                self._refresh_status()
                try:
                    self.save()
                except OSError as exc:
                    self._status.last_error = f"state not saved: {exc}"
                self._wake.clear()
                await self._wake.wait()
                continue
            await self._warm(prefix)

    async def _warm(self, prefix: _Prefix) -> None:
        self._warming = True
        self._status.state = "pending"
        started = self._clock()
        try:
            # Rendered again whenever a template is known: it may read the clock (strftime_now), so stored ids go
            # stale. A prefix restored from the state file has only its ids until a request observes it again.
            if prefix.template is not None or prefix.token_ids is None:
                await self._wait_idle()
                if not self._retained(prefix):
                    return
                self._status.state = "in_progress"
                first = await self._ids_for(prefix.template, _PROBES[0])
                second = await self._ids_for(prefix.template, _PROBES[1])
                token_ids = common_prefix(first, second)
                recheck, prefix.recheck = prefix.recheck, False
                if recheck and token_ids == prefix.token_ids:
                    prefix.warmed = True
                    return
                if token_ids != prefix.token_ids:
                    prefix.token_ids = token_ids
                    self._dirty = True
            ends = chunk_ends(len(prefix.token_ids), self._config.chunk_pages,
                              self._partial_prefixes)
            exact_id = (next(self._exact_ids)
                        if self._exact_chunks and len(ends) > 1 else 0)
            completed = False
            try:
                await self._run_chunks(prefix, ends, exact_id)
                completed = True
            except _Dropped:
                return
            finally:
                if exact_id and not completed and self._release_exact:
                    await self._release_exact()
            prefix.warmed = True
            pages = len(prefix.token_ids) // PAGE_TOKENS
            tokens = (len(prefix.token_ids)
                      if self._partial_prefixes else pages * PAGE_TOKENS)
            self._status.tokens_warmed += tokens
            self._status.last_duration_s = round(self._clock() - started, 3)
            self._status.history = (
                self._status.history +
                [{
                    "key": prefix.key[:12],
                    "lora_name": prefix.lora_name,
                    "tokens": tokens,
                    "requests": len(ends),
                    "duration_s": self._status.last_duration_s,
                }])[-self._config.max_prefixes:]
            logger.info(
                "Prefix warm-up: %d tokens (%d pages) for adapter %r in %d "
                "requests, %.2f s", tokens, pages, prefix.lora_name, len(ends),
                self._status.last_duration_s)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # A failed warm-up never takes the server down.
            prefix.failed = True
            self._status.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Prefix warm-up failed: %s", exc)
        finally:
            self._warming = False
            # A newer instance of the key (dropped, then queued again) keeps its own waiters.
            if self._prefixes.get(prefix.key) in (None, prefix):
                self._release_waiters(
                    prefix.key, WARMED
                    if prefix.warmed else FAILED if prefix.failed else DROPPED)
            self._refresh_status()

    async def _run_chunks(self, prefix: _Prefix, ends: List[int],
                          exact_id: int) -> None:
        """Send the prefix's requests; raises _Dropped when the prefix
        leaves the list meanwhile."""
        restarts = 0
        reclaims: Optional[int] = None
        index = 0
        while index < len(ends):
            self._status.state = "pending"
            await self._wait_idle()
            if not self._retained(prefix):
                raise _Dropped()
            self._status.state = "in_progress"
            last = index == len(ends) - 1
            exact = (ExactChunk(len(prefix.token_ids), exact_id, last)
                     if exact_id else None)
            chunk_started = self._clock()
            try:
                reclaims = await self._run_chunk(
                    prefix.token_ids[:ends[index]], prefix.lora_name, last,
                    exact, reclaims if index > 0 else None,
                    ends[index - 1] if index > 0 else 0)
            except CachePublicationLost:
                raise RuntimeError(
                    "the context cache did not keep the previous warm-up "
                    "request's pages (record limit full of pinned records?)"
                ) from None
            except CacheReclaimed:
                restarts += 1
                if restarts > _MAX_RESTARTS:
                    raise RuntimeError(
                        "the context cache kept evicting pages while the "
                        "prefix was warmed") from None
                index = 0
                reclaims = None
                continue
            self._status.chunks += 1
            # A client request arriving during warm-up waits for at most one of these.
            self._status.longest_request_s = max(
                self._status.longest_request_s or 0.0,
                round(self._clock() - chunk_started, 3))
            index += 1

    def _release_waiters(self, key: str, outcome: str) -> None:
        for waiter in self._waiters.pop(key, []):
            if not waiter.done():
                waiter.set_result(outcome)

    def _refresh_status(self) -> None:
        status = self._status
        status.prefixes = len(self._prefixes)
        status.warmed_prefixes = sum(prefix.warmed
                                     for prefix in self._prefixes.values())
        status.candidates = len(self._candidates)
        if self._warming:
            return
        if self._next() is not None:
            status.state = "pending"
        elif status.warmed_prefixes:
            status.state = "done"
        else:
            status.state = "idle"

    def status(self) -> Dict[str, Any]:
        status = replace(self._status)
        return {
            "state": status.state,
            "prefixes": status.prefixes,
            "warmed_prefixes": status.warmed_prefixes,
            "tokens_warmed": status.tokens_warmed,
            "requests": status.chunks,
            "longest_request_s": status.longest_request_s,
            "last_duration_s": status.last_duration_s,
            "last_error": status.last_error,
            "candidates": status.candidates,
            "chunk_pages": self._config.chunk_pages,
            "exact_chunks": self._exact_chunks,
            "recent": list(status.history),
        }
