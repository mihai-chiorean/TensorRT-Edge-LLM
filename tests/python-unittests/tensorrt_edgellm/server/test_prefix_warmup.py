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
"""Idle-time prefix warm-up: learning, persistence, scheduling, wiring."""

import asyncio
import json
import os
import stat
from types import SimpleNamespace

import pytest

import tensorrt_edgellm.server.runtime.engine_client as engine_client_module
import tensorrt_edgellm.server.runtime.prefix_warmup as warmup_module
from tensorrt_edgellm.server.api.errors import UnsupportedFeatureError
from tensorrt_edgellm.server.config import (ApiConfig, PrefixWarmupConfig,
                                            ServerConfigError,
                                            parse_server_config)
from tensorrt_edgellm.server.parsing.tool_calling import validate_tool_request
from tensorrt_edgellm.server.runtime.engine import (SamplingParams,
                                                    _restores_exact_lengths)

PAGE_TOKENS = warmup_module.PAGE_TOKENS
STATE_FILE = warmup_module.STATE_FILE
PrefixWarmup = warmup_module.PrefixWarmup
chunk_ends = warmup_module.chunk_ends
common_prefix = warmup_module.common_prefix
prefix_template = warmup_module.prefix_template

_SYSTEM = {"role": "system", "content": "You are a household robot."}
_TOOLS = [{
    "type": "function",
    "function": {
        "name": "move",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    }
}]


def _template(messages, tools=_TOOLS, lora_name="tools"):
    return prefix_template(messages, validate_tool_request(messages, tools),
                           SamplingParams(lora_name=lora_name))


def _prefix_tokens(pages, tail=3):
    return list(range(1000, 1000 + pages * PAGE_TOKENS + tail))


class _FakeEngine:
    """Renders a prompt as fixed prefix ids plus one id per user character."""

    def __init__(self, prefix_ids):
        self.prefix_ids = prefix_ids
        self.chunks = []
        self.exact = []
        self.busy = False
        self.fail = False
        self.after_chunk = None
        # Reclaimed-page counter, or None for a cache that has none; evict_before(call) runs before a request's
        # lease is taken, where a client request could evict pages.
        self.reclaimed = None
        self.evict_before = None
        self.calls = 0

    async def ids_for(self, template, probe):
        return self.prefix_ids + [ord(char) for char in probe]

    async def run_chunk(self,
                        token_ids,
                        lora_name,
                        pin,
                        exact=None,
                        reclaims=None,
                        cached_tokens=0):
        if self.fail:
            raise RuntimeError("engine refused")
        self.calls += 1
        if self.evict_before is not None:
            self.evict_before(self.calls)
        if reclaims is not None and self.reclaimed != reclaims:
            raise warmup_module.CacheReclaimed()
        self.chunks.append((len(token_ids), lora_name, pin))
        self.exact.append(exact)
        await asyncio.sleep(0)
        if self.after_chunk is not None:
            hooked = self.after_chunk(len(self.chunks))
            if asyncio.iscoroutine(hooked):
                await hooked
        return self.reclaimed


def _warmup(tmp_path, engine, **overrides):
    overrides.setdefault("chunk_pages", 1)
    config = PrefixWarmupConfig(state_dir=str(tmp_path),
                                idle_seconds=0.0,
                                **overrides)
    return PrefixWarmup(config,
                        ids_for=engine.ids_for,
                        run_chunk=engine.run_chunk,
                        busy=lambda: engine.busy)


async def _settle(warmup, predicate, limit=200):
    for _ in range(limit):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"warm-up did not settle: {warmup.status()}")


def test_template_keeps_only_the_leading_system_messages_and_tools():
    # Given two requests with the same system message and tools but different user turns
    first = _template([_SYSTEM, {"role": "user", "content": "fetch a cup"}])
    second = _template([_SYSTEM, {"role": "user", "content": "open the door"}])
    # Then they share one prefix key, and no user text is part of the template
    assert first.key() == second.key()
    assert first.messages == [_SYSTEM]
    assert "cup" not in json.dumps(first.messages)
    # And the adapter is part of the identity
    assert _template([_SYSTEM], lora_name="").key() != first.key()


def test_template_is_absent_without_a_shared_prefix_or_with_media():
    assert _template([{"role": "user", "content": "hi"}], tools=None) is None
    media = {
        "role": "system",
        "content": [{
            "type": "image_url",
            "image_url": {
                "url": "file:///x.png"
            }
        }]
    }
    assert _template([media, {"role": "user", "content": "hi"}]) is None


def test_chunk_ends_cover_every_full_page_and_send_the_whole_prefix_last():
    prefix_length = 36 * PAGE_TOKENS + 51
    ends = chunk_ends(prefix_length, 1)
    assert len(ends) == 36
    assert ends[:2] == [PAGE_TOKENS, 2 * PAGE_TOKENS]
    assert ends[-1] == prefix_length
    assert all(end % PAGE_TOKENS == 0 for end in ends[:-1])
    assert chunk_ends(prefix_length,
                      8)[:2] == [8 * PAGE_TOKENS, 16 * PAGE_TOKENS]
    assert chunk_ends(prefix_length, 0) == [prefix_length]
    assert chunk_ends(PAGE_TOKENS - 1, 1) == []
    assert common_prefix([1, 2, 3, 9], [1, 2, 3, 8, 7]) == [1, 2, 3]


def test_learned_prefix_is_warmed_in_page_chunks_and_pinned_on_the_last(
        tmp_path):
    engine = _FakeEngine(_prefix_tokens(3))

    async def exercise():
        warmup = _warmup(tmp_path, engine)
        warmup.start()
        # Given one request with a prefix, nothing is learned yet
        warmup.observe(_template([_SYSTEM, {"role": "user", "content": "x"}]))
        await asyncio.sleep(0.05)
        assert engine.chunks == []
        # When a second request shares it
        warmup.observe(_template([_SYSTEM, {"role": "user", "content": "y"}]))
        await _settle(warmup, lambda: warmup.status()["state"] == "done")
        await warmup.stop()
        return warmup.status()

    status = asyncio.run(exercise())
    # Then the common prefix is computed one page per request, pinned only at the end
    assert engine.chunks == [(PAGE_TOKENS, "tools", False),
                             (2 * PAGE_TOKENS, "tools", False),
                             (3 * PAGE_TOKENS + 3, "tools", True)]
    assert status["tokens_warmed"] == 3 * PAGE_TOKENS
    assert status["warmed_prefixes"] == 1
    assert status["requests"] == 3
    assert status["longest_request_s"] is not None
    assert status["last_error"] is None
    # And the persisted state holds the prefix ids only, not the probe or user text
    state = json.loads((tmp_path / STATE_FILE).read_text())
    assert state["prefixes"][0]["token_ids"] == engine.prefix_ids
    assert state["prefixes"][0]["lora_name"] == "tools"
    assert "household" not in (tmp_path / STATE_FILE).read_text()


def test_state_is_written_for_the_owner_only(tmp_path):
    # Given a state directory that does not exist yet and a permissive umask
    state_dir = tmp_path / "state"
    engine = _FakeEngine(_prefix_tokens(1))
    old_umask = os.umask(0o022)

    async def exercise():
        warmup = _warmup(state_dir, engine)
        warmup.start()
        for _ in range(2):
            warmup.observe(_template([_SYSTEM]))
        await _settle(warmup, lambda: warmup.status()["state"] == "done")
        await warmup.stop()

    try:
        asyncio.run(exercise())
    finally:
        os.umask(old_umask)
    # Then the directory and the file holding the prefix ids are owner-only
    assert stat.S_IMODE(os.stat(state_dir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(state_dir / STATE_FILE).st_mode) == 0o600
    assert json.loads((state_dir / STATE_FILE).read_text())["prefixes"]


def test_restarted_server_warms_the_persisted_prefix_without_a_client(
        tmp_path):
    engine = _FakeEngine(_prefix_tokens(2))

    async def learn():
        warmup = _warmup(tmp_path, engine)
        warmup.start()
        for _ in range(2):
            warmup.observe(
                _template([_SYSTEM, {
                    "role": "user",
                    "content": "x"
                }]))
        await _settle(warmup, lambda: warmup.status()["state"] == "done")
        await warmup.stop()

    asyncio.run(learn())
    restarted = _FakeEngine(prefix_ids=None)

    async def restart():
        warmup = _warmup(tmp_path, restarted)
        warmup.load()
        # Given a restart, the prefix is pending before any request
        assert warmup.status()["state"] == "pending"
        warmup.start()
        await _settle(warmup, lambda: warmup.status()["state"] == "done")
        await warmup.stop()

    asyncio.run(restart())
    # Then the persisted ids are warmed without re-deriving them
    assert restarted.chunks[-1] == (2 * PAGE_TOKENS + 3, "tools", True)
    assert len(restarted.chunks) == 2


def test_a_known_template_is_rendered_again_before_each_warm_up(tmp_path):
    engine = _FakeEngine(_prefix_tokens(2))

    async def exercise():
        warmup = _warmup(tmp_path, engine)
        warmup.start()
        key = warmup.request(_template([_SYSTEM]))
        await asyncio.wait_for(warmup.wait_warmed(key), 2)
        # Given a template that reads the clock and renders differently now
        engine.prefix_ids = _prefix_tokens(3)
        # When the prefix is warmed again
        key = warmup.request(_template([_SYSTEM]))
        outcome = await asyncio.wait_for(warmup.wait_warmed(key), 2)
        await warmup.stop()
        return outcome

    # Then the second warm-up sends the prefix as rendered now
    assert asyncio.run(exercise()) == warmup_module.WARMED
    assert engine.chunks[-1] == (3 * PAGE_TOKENS + 3, "tools", True)


@pytest.mark.parametrize("renders_now, chunks", [(2, 2), (3, 5)])
def test_a_restored_prefix_is_rendered_again_once_a_request_brings_its_template(
        tmp_path, renders_now, chunks):
    engine = _FakeEngine(_prefix_tokens(2))

    async def learn():
        warmup = _warmup(tmp_path, engine)
        key = warmup.request(_template([_SYSTEM]))
        warmup.start()
        await asyncio.wait_for(warmup.wait_warmed(key), 2)
        await warmup.stop()

    asyncio.run(learn())
    restarted = _FakeEngine(prefix_ids=None)

    async def restart():
        warmup = _warmup(tmp_path, restarted)
        warmup.load()
        warmup.start()
        await _settle(warmup, lambda: warmup.status()["state"] == "done")
        # Given a prefix warmed from its stored ids after a restart, whose
        # template renders the same or a longer prefix today
        restarted.prefix_ids = _prefix_tokens(renders_now)
        # When a client request brings its template
        warmup.observe(_template([_SYSTEM, {"role": "user", "content": "x"}]))
        await _settle(
            warmup, lambda: all(prefix.warmed and not prefix.recheck
                                for prefix in warmup._prefixes.values()))
        await warmup.stop()

    asyncio.run(restart())
    # Then it is warmed again only if the rendering changed
    assert len(restarted.chunks) == chunks
    assert restarted.chunks[-1][0] == renders_now * PAGE_TOKENS + 3


def test_inflight_batching_turns_prefix_warmup_off(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    llm = _WarmupLLM(_prefix_tokens(1))
    # Given an in-flight batching engine, where clients can evict a
    # prefix's pages during its warm-up
    llm._engine = object()
    config = ApiConfig(prefix_warmup=PrefixWarmupConfig(
        state_dir=str(tmp_path), idle_seconds=0.0))

    async def exercise():
        client = engine_client_module.EngineClient(llm, config)
        try:
            return client._warmup
        finally:
            llm._engine = None
            await client.close()

    # When the server starts with warm-up enabled
    # Then warm-up is off
    assert asyncio.run(exercise()) is None


def test_cancelled_waits_leave_no_waiter_behind(tmp_path):
    engine = _FakeEngine(_prefix_tokens(1))
    # Given a server too busy to warm a requested prefix
    engine.busy = True

    async def exercise():
        warmup = _warmup(tmp_path, engine)
        key = warmup.request(_template([_SYSTEM]))
        warmup.start()
        # When many waits on it are cancelled
        for _ in range(50):
            task = asyncio.ensure_future(warmup.wait_warmed(key))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        left = dict(warmup._waiters)
        await warmup.stop()
        return left

    # Then none of them is kept
    assert asyncio.run(exercise()) == {}


def test_warm_up_waits_while_a_client_request_runs(tmp_path):
    engine = _FakeEngine(_prefix_tokens(2))

    async def exercise():
        warmup = _warmup(tmp_path, engine, min_requests=1)
        engine.busy = True
        warmup.start()
        warmup.observe(_template([_SYSTEM]))
        await asyncio.sleep(0.2)
        # Given a busy server, no warm-up request starts
        assert engine.chunks == []
        assert warmup.status()["state"] == "pending"
        # When it goes idle, the warm-up runs
        engine.busy = False
        await _settle(warmup, lambda: warmup.status()["state"] == "done")
        await warmup.stop()

    asyncio.run(exercise())
    assert len(engine.chunks) == 2


def test_failed_warm_up_is_reported_and_does_not_stop_the_loop(tmp_path):
    engine = _FakeEngine(_prefix_tokens(1))

    async def exercise():
        warmup = _warmup(tmp_path, engine, min_requests=1)
        engine.fail = True
        warmup.start()
        warmup.observe(_template([_SYSTEM]))
        await _settle(warmup, lambda: warmup.status()["last_error"])
        engine.fail = False
        key = warmup.request(_template([_SYSTEM]))
        await asyncio.wait_for(warmup.wait_warmed(key), 2)
        await warmup.stop()
        return warmup.status()

    status = asyncio.run(exercise())
    assert "engine refused" in status["last_error"]
    assert status["warmed_prefixes"] == 1


def test_only_the_most_recent_prefixes_are_kept(tmp_path):
    engine = _FakeEngine(_prefix_tokens(1))
    warmup = _warmup(tmp_path, engine, min_requests=1, max_prefixes=2)
    for index in range(3):
        warmup.observe(
            _template([{
                "role": "system",
                "content": f"persona {index}"
            }]))
    assert warmup.status()["prefixes"] == 2


def test_cli_requires_context_reuse_for_warm_up(tmp_path):
    config = parse_server_config([
        "model", "--enable-context-reuse", "--prefix-warmup-dir",
        str(tmp_path), "--prefix-warmup-chunk-pages", "0"
    ])
    assert config.api.prefix_warmup == PrefixWarmupConfig(
        state_dir=str(tmp_path), chunk_pages=0)
    assert PrefixWarmupConfig().chunk_pages == 1
    with pytest.raises(ServerConfigError, match="enable-context-reuse"):
        parse_server_config(["model", "--prefix-warmup-dir", str(tmp_path)])
    with pytest.raises(ServerConfigError, match="chunk_pages"):
        PrefixWarmupConfig(chunk_pages=-1)


class _NativeRequest(SimpleNamespace):
    pass


class _WarmupLLM:
    """The slice of LLM the warm-up path calls."""

    model_dir = "model"
    model_id = "fake"

    def __init__(self, prefix_ids):
        self.prefix_ids = prefix_ids
        self.completed = []
        self.active_during_run = []
        self.client = None

    def _make_generation_request(self, messages, params, **_kwargs):
        return _NativeRequest(messages=messages, params=params)

    def _make_completion_request(self, prompt, params):
        return _NativeRequest(pre_tokenized_input_ids=[prompt], params=params)

    def _prompt_token_ids(self, request):
        user = request.messages[-1]["content"]
        return self.prefix_ids + [ord(char) for char in user]

    def _complete_prepared_request(self, request, params, _tool_config,
                                   **_kwargs):
        self.completed.append(request)
        self.active_during_run.append(self.client._has_client_requests())

    def close(self):
        pass


def _capabilities(_llm):
    return engine_client_module.EngineCapabilities(
        chat=True,
        transcription=False,
        speech=False,
        input_modalities=("text", ),
        output_modalities=("text", ),
        max_model_len=None,
        max_input_len=None,
        max_batch_size=1,
        max_num_seqs=1,
        kv_cache_dtype="fp16",
        speculative_decoding=False,
        speculative_method="",
        context_reuse=True)


def test_engine_client_learns_from_chat_requests_and_pins_the_final_request(
        tmp_path, monkeypatch):
    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    llm = _WarmupLLM(_prefix_tokens(2))
    config = ApiConfig(prefix_warmup=PrefixWarmupConfig(
        state_dir=str(tmp_path), idle_seconds=0.0, chunk_pages=1))

    async def exercise():
        client = engine_client_module.EngineClient(llm, config)
        llm.client = client
        client.start()
        # Given two client chat requests with the same system message and tools
        for text in ("fetch a cup", "open the door"):
            prepared = await client.prepare_request(
                [_SYSTEM, {
                    "role": "user",
                    "content": text
                }],
                SamplingParams(lora_name="tools"),
                tools=_TOOLS)
            prepared.release()
        await _settle(client.prefix_warmup,
                      lambda: client.prefix_warmup.status()["state"] == "done")
        status = client.prefix_warmup.status()
        await client.close()
        return status, client

    status, client = asyncio.run(exercise())
    # Then the warm-up sends pre-tokenized, prefill-only requests on the adapter
    warm = [request for request in llm.completed]
    assert [len(request.pre_tokenized_input_ids[0])
            for request in warm] == [PAGE_TOKENS, 2 * PAGE_TOKENS + 3]
    assert [request.context_cache_pin_prefix
            for request in warm] == [False, True]
    assert all(request.params.lora_name == "tools" for request in warm)
    assert all(request.params.cache_generated_tokens is False
               for request in warm)
    assert all(request.params.max_tokens == 1 for request in warm)
    # And its own leases never count as client work
    assert llm.active_during_run == [False, False]
    assert client.active_requests == 0
    assert status["tokens_warmed"] == 2 * PAGE_TOKENS


def test_warm_prefix_api_is_refused_when_warm_up_is_disabled(monkeypatch):
    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    client = engine_client_module.EngineClient(_WarmupLLM([]), ApiConfig())
    tool_config = validate_tool_request([_SYSTEM], _TOOLS)

    with pytest.raises(UnsupportedFeatureError, match="prefix-warmup-dir"):
        asyncio.run(
            client.warm_prefix([_SYSTEM], tool_config, SamplingParams()))
    assert client.prefix_warmup is None


def test_warm_endpoint_warms_a_prefix_and_health_reports_it(
        tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from tensorrt_edgellm.server.api.app import create_app

    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    llm = _WarmupLLM(_prefix_tokens(1))
    llm.lora_names = lambda: ["tools"]
    config = ApiConfig(enable_auto_tool_choice=True,
                       prefix_warmup=PrefixWarmupConfig(
                           state_dir=str(tmp_path), idle_seconds=0.0))
    client = engine_client_module.EngineClient(llm, config)
    llm.client = client

    with TestClient(create_app(client, config)) as http:
        # Given a request naming the shared prefix to warm
        response = http.post("/v1/cache/warm?wait=true",
                             json={
                                 "model": "fake",
                                 "lora_name": "tools",
                                 "messages": [_SYSTEM],
                                 "tools": _TOOLS,
                             })
        health = http.get("/health").json()

    # Then it is warmed before the response, and /health reports the state
    assert response.status_code == 200
    assert response.json()["warmed_prefixes"] == 1
    assert health["prefix_warmup"]["state"] == "done"
    assert health["prefix_warmup"]["tokens_warmed"] == PAGE_TOKENS
    assert llm.completed[-1].context_cache_pin_prefix is True


def test_waiting_on_a_prefix_that_is_dropped_returns(tmp_path):
    engine = _FakeEngine(_prefix_tokens(1))

    async def exercise():
        warmup = _warmup(tmp_path, engine, max_prefixes=1)
        # Given a queued prefix that someone waits on, before the loop runs
        first = warmup.request(_template([{"role": "system", "content": "a"}]))
        waiter = asyncio.ensure_future(warmup.wait_warmed(first))
        await asyncio.sleep(0)
        # When a newer prefix displaces it
        warmup.request(_template([{"role": "system", "content": "b"}]))
        # Then the wait ends instead of hanging, and says the prefix was dropped
        assert await asyncio.wait_for(waiter, 1) == warmup_module.DROPPED
        assert await warmup.wait_warmed("unknown") == warmup_module.DROPPED

    asyncio.run(exercise())


def test_state_from_another_deployment_is_ignored(tmp_path):
    engine = _FakeEngine(_prefix_tokens(1))
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer.json").write_text("v1")
    state = tmp_path / "state"

    def make():
        return PrefixWarmup(PrefixWarmupConfig(state_dir=str(state)),
                            ids_for=engine.ids_for,
                            run_chunk=engine.run_chunk,
                            busy=lambda: False,
                            deployment=warmup_module.deployment_fingerprint(
                                str(model)))

    # Given a prefix learned on one tokenizer
    learned = make()
    learned.request(_template([_SYSTEM]))
    learned._prefixes[next(iter(learned._prefixes))].token_ids = [1, 2]
    learned.save()
    same = make()
    same.load()
    assert same.status()["prefixes"] == 1
    # When the tokenizer changes, the persisted ids are not loaded
    (model / "tokenizer.json").write_text("v2")
    reloaded = make()
    reloaded.load()
    assert reloaded.status()["prefixes"] == 0
    assert "another model" in reloaded.status()["last_error"]


def test_requests_that_bypass_the_cache_are_not_learned(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    llm = _WarmupLLM(_prefix_tokens(1))
    config = ApiConfig(prefix_warmup=PrefixWarmupConfig(
        state_dir=str(tmp_path), min_requests=1, chunk_pages=1))

    async def exercise():
        client = engine_client_module.EngineClient(llm, config)
        prepared = await client.prepare_request(
            [_SYSTEM, {
                "role": "user",
                "content": "x"
            }],
            SamplingParams(reuse_context=False),
            tools=_TOOLS)
        prepared.release()
        return client.prefix_warmup.status()

    assert asyncio.run(exercise())["prefixes"] == 0


def test_a_forced_tool_choice_is_part_of_the_prefix_and_renders_again():
    tool_config = validate_tool_request([_SYSTEM], _TOOLS, {
        "type": "function",
        "function": {
            "name": "move"
        }
    })
    template = prefix_template([_SYSTEM], tool_config, SamplingParams())
    assert template.key() != _template([_SYSTEM], lora_name="").key()
    again = validate_tool_request([_SYSTEM], template.tools,
                                  template.tool_choice)
    assert again.forced_name == "move"


def test_prefixes_are_warmed_least_recently_used_first(tmp_path):
    engine = _FakeEngine(_prefix_tokens(1))
    order = []

    async def ids_for(template, probe):
        if probe == "a":
            order.append(template.messages[0]["content"])
        return engine.prefix_ids + [ord(probe)]

    async def exercise():
        warmup = PrefixWarmup(PrefixWarmupConfig(state_dir=str(tmp_path),
                                                 idle_seconds=0.0),
                              ids_for=ids_for,
                              run_chunk=engine.run_chunk,
                              busy=lambda: False,
                              wall_clock=iter(range(10)).__next__)
        warmup.request(_template([{"role": "system", "content": "older"}]))
        warmup.request(_template([{"role": "system", "content": "newer"}]))
        warmup.start()
        await _settle(warmup, lambda: warmup.status()["warmed_prefixes"] == 2)
        await warmup.stop()

    asyncio.run(exercise())
    assert order == ["older", "newer"]


def test_a_prefix_displaced_while_waiting_for_idle_is_not_warmed(tmp_path):
    engine = _FakeEngine(_prefix_tokens(1))

    async def exercise():
        warmup = _warmup(tmp_path, engine, max_prefixes=1)
        engine.busy = True
        warmup.start()
        # Given a prefix queued while the server is busy
        warmup.request(_template([{"role": "system", "content": "a"}]))
        await asyncio.sleep(0.1)
        # When a newer prefix displaces it before the server goes idle
        warmup.request(_template([{"role": "system", "content": "b"}]))
        engine.busy = False
        await _settle(warmup, lambda: warmup.status()["state"] == "done")
        await warmup.stop()

    asyncio.run(exercise())
    # Then only the retained prefix is computed
    assert len(engine.chunks) == 1


def test_exact_chunks_name_the_whole_prefix_and_release_on_the_last(tmp_path):
    engine = _FakeEngine(_prefix_tokens(3))

    async def exercise():
        warmup = PrefixWarmup(PrefixWarmupConfig(state_dir=str(tmp_path),
                                                 idle_seconds=0.0,
                                                 chunk_pages=1),
                              ids_for=engine.ids_for,
                              run_chunk=engine.run_chunk,
                              busy=lambda: False,
                              exact_chunks=True)
        # Given exact chunks and a three-page prefix
        key = warmup.request(_template([_SYSTEM]))
        warmup.start()
        outcome = await asyncio.wait_for(warmup.wait_warmed(key), 2)
        await warmup.stop()
        return outcome, warmup.status()

    outcome, status = asyncio.run(exercise())
    # Then every request names the whole prefix under one id, and only the last frees the history
    total = len(engine.prefix_ids)
    assert outcome == warmup_module.WARMED
    assert [(exact.prefix_tokens, exact.release)
            for exact in engine.exact] == [(total, False), (total, False),
                                           (total, True)]
    assert len({exact.prefix_id for exact in engine.exact}) == 1
    assert status["exact_chunks"] is True


def test_a_prefix_in_one_request_is_not_an_exact_chunk(tmp_path):
    engine = _FakeEngine(_prefix_tokens(3))

    async def exercise():
        warmup = PrefixWarmup(PrefixWarmupConfig(state_dir=str(tmp_path),
                                                 idle_seconds=0.0,
                                                 chunk_pages=0),
                              ids_for=engine.ids_for,
                              run_chunk=engine.run_chunk,
                              busy=lambda: False,
                              exact_chunks=True)
        key = warmup.request(_template([_SYSTEM]))
        warmup.start()
        await asyncio.wait_for(warmup.wait_warmed(key), 2)
        await warmup.stop()

    asyncio.run(exercise())
    assert engine.exact == [None]


def test_a_prefix_starts_over_when_the_cache_reclaims_pages_between_requests(
        tmp_path):
    engine = _FakeEngine(_prefix_tokens(3))
    released = []

    # Given a client request that evicts two pages between the warm-up's second and third requests
    engine.reclaimed = 0

    def evict(call):
        if call == 3:
            engine.reclaimed += 2

    engine.evict_before = evict

    async def release():
        released.append(True)

    async def exercise():
        warmup = PrefixWarmup(PrefixWarmupConfig(state_dir=str(tmp_path),
                                                 idle_seconds=0.0,
                                                 chunk_pages=1),
                              ids_for=engine.ids_for,
                              run_chunk=engine.run_chunk,
                              busy=lambda: False,
                              release_exact=release,
                              exact_chunks=True)
        key = warmup.request(_template([_SYSTEM]))
        warmup.start()
        outcome = await asyncio.wait_for(warmup.wait_warmed(key), 2)
        await warmup.stop()
        return outcome

    # When the warm-up continues
    outcome = asyncio.run(exercise())
    # Then it starts over from the first page instead of sending the third
    # request, which could recompute every evicted page at once
    assert outcome == warmup_module.WARMED
    assert [length for length, _, _ in engine.chunks] == [
        PAGE_TOKENS, 2 * PAGE_TOKENS, PAGE_TOKENS, 2 * PAGE_TOKENS,
        3 * PAGE_TOKENS + 3
    ]
    assert len({exact.prefix_id for exact in engine.exact}) == 1
    assert released == []


def test_a_prefix_the_cache_keeps_evicting_fails_and_frees_its_history(
        tmp_path):
    engine = _FakeEngine(_prefix_tokens(3))
    released = []
    engine.reclaimed = 0

    def evict(_call):
        engine.reclaimed += 1

    engine.evict_before = evict

    async def release():
        released.append(True)

    async def exercise():
        warmup = PrefixWarmup(PrefixWarmupConfig(state_dir=str(tmp_path),
                                                 idle_seconds=0.0,
                                                 chunk_pages=1),
                              ids_for=engine.ids_for,
                              run_chunk=engine.run_chunk,
                              busy=lambda: False,
                              release_exact=release,
                              exact_chunks=True)
        # Given a cache that reclaims pages between every two requests
        key = warmup.request(_template([_SYSTEM]))
        warmup.start()
        outcome = await asyncio.wait_for(warmup.wait_warmed(key), 2)
        await warmup.stop()
        return outcome, warmup.status()

    outcome, status = asyncio.run(exercise())
    # Then the warm-up gives up after a bounded number of restarts, reports it, and frees the FP16 history
    assert outcome == warmup_module.FAILED
    assert "evicting" in status["last_error"]
    assert len(engine.chunks) == 1 + warmup_module._MAX_RESTARTS
    assert all(length == PAGE_TOKENS for length, _, _ in engine.chunks)
    assert released == [True]


def test_exact_history_is_freed_when_the_prefix_is_displaced_midway(tmp_path):
    engine = _FakeEngine(_prefix_tokens(3))
    released = []

    async def release():
        released.append(True)

    async def exercise():
        warmup = PrefixWarmup(PrefixWarmupConfig(state_dir=str(tmp_path),
                                                 idle_seconds=0.0,
                                                 chunk_pages=1,
                                                 max_prefixes=1),
                              ids_for=engine.ids_for,
                              run_chunk=engine.run_chunk,
                              busy=lambda: False,
                              release_exact=release,
                              exact_chunks=True)
        first = warmup.request(_template([{"role": "system", "content": "a"}]))
        # Given a newer prefix that displaces the first after its first request
        engine.after_chunk = lambda count: count == 1 and warmup.request(
            _template([{
                "role": "system",
                "content": "b"
            }]))
        waiter = asyncio.ensure_future(warmup.wait_warmed(first))
        warmup.start()
        outcome = await asyncio.wait_for(waiter, 2)
        await _settle(warmup, lambda: warmup.status()["state"] == "done")
        await warmup.stop()
        return outcome

    outcome = asyncio.run(exercise())
    # Then the first prefix's requests stop, its history is freed, and its waiter hears it was dropped
    assert outcome == warmup_module.DROPPED
    assert released == [True]
    assert engine.exact[0].prefix_id != engine.exact[-1].prefix_id


def test_a_prefix_shorter_than_a_page_is_warmed_when_the_cache_restores_exact_lengths(
        tmp_path):
    assert chunk_ends(50, 1, partial=True) == [50]
    assert chunk_ends(50, 1) == []
    for partial in (False, True):
        engine = _FakeEngine(list(range(1000, 1050)))

        async def exercise():
            warmup = PrefixWarmup(PrefixWarmupConfig(state_dir=str(
                tmp_path / str(partial)),
                                                     idle_seconds=0.0,
                                                     chunk_pages=1),
                                  ids_for=engine.ids_for,
                                  run_chunk=engine.run_chunk,
                                  busy=lambda: False,
                                  partial_prefixes=partial)
            key = warmup.request(_template([_SYSTEM]))
            warmup.start()
            await asyncio.wait_for(warmup.wait_warmed(key), 2)
            await warmup.stop()
            return warmup.status()

        status = asyncio.run(exercise())
        # Then a hybrid model gets the 50-token prefix in one pinned request; an attention-only model none
        if partial:
            assert engine.chunks == [(50, "tools", True)]
            assert status["tokens_warmed"] == 50
        else:
            assert engine.chunks == []


def test_engine_client_sends_exact_chunks_when_the_engine_supports_them(
        tmp_path, monkeypatch):
    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    sent = {}
    for supported, requested in ((True, True), (False, True), (True, False)):
        llm = _WarmupLLM(_prefix_tokens(2))
        llm.supports_exact_chunks = supported
        config = ApiConfig(prefix_warmup=PrefixWarmupConfig(
            state_dir=str(tmp_path / f"{supported}-{requested}"),
            idle_seconds=0.0,
            chunk_pages=1,
            exact_chunks=requested))

        async def exercise():
            client = engine_client_module.EngineClient(llm, config)
            llm.client = client
            client.start()
            result = await client.warm_prefix(
                [_SYSTEM],
                validate_tool_request([_SYSTEM], _TOOLS),
                SamplingParams(lora_name="tools"),
                wait=True)
            status = client.prefix_warmup.status()
            await client.close()
            return result, status

        result, status = asyncio.run(exercise())
        assert result["outcome"] == warmup_module.WARMED
        sent[supported, requested] = llm.completed
        assert status["exact_chunks"] is (supported and requested)
        assert status["chunk_pages"] == 1

    # Then an engine that supports them gets the whole prefix's length and id on every request, release on the last
    total = 2 * PAGE_TOKENS + 3
    assert [(request.exact_chunk_prefix_tokens, request.exact_chunk_release)
            for request in sent[True, True]] == [(total, False), (total, True)]
    assert sent[True, True][0].exact_chunk_prefix_id == sent[
        True, True][1].exact_chunk_prefix_id != 0
    # And an engine that does not, or a server without the flag, sends ordinary requests
    for key in ((False, True), (True, False)):
        assert len(sent[key]) == 2
        assert not any(
            hasattr(request, "exact_chunk_prefix_tokens")
            for request in sent[key])


def test_warm_endpoint_reports_a_failed_warm_up_with_500(
        tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from tensorrt_edgellm.server.api.app import create_app

    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    llm = _WarmupLLM(_prefix_tokens(1))
    llm.lora_names = lambda: ["tools"]

    def refuse(*_args, **_kwargs):
        raise RuntimeError("engine refused")

    llm._complete_prepared_request = refuse
    config = ApiConfig(enable_auto_tool_choice=True,
                       prefix_warmup=PrefixWarmupConfig(
                           state_dir=str(tmp_path), idle_seconds=0.0))
    client = engine_client_module.EngineClient(llm, config)
    llm.client = client

    with TestClient(create_app(client, config)) as http:
        # Given a prefix whose warm-up request fails
        response = http.post("/v1/cache/warm?wait=true",
                             json={
                                 "model": "fake",
                                 "lora_name": "tools",
                                 "messages": [_SYSTEM],
                                 "tools": _TOOLS,
                             })

    # Then waiting for it does not report success
    assert response.status_code == 500
    assert response.json()["outcome"] == warmup_module.FAILED
    assert "engine refused" in response.json()["last_error"]


def test_cli_defaults_to_plain_one_page_chunks_and_turns_exact_chunks_on():
    # Given a server started with warm-up and no chunk flags
    config = parse_server_config(
        ["model", "--enable-context-reuse", "--prefix-warmup-dir", "state"])
    # Then it warms in plain one-page chunks
    assert config.api.prefix_warmup.chunk_pages == 1
    assert config.api.prefix_warmup.exact_chunks is False
    assert PrefixWarmupConfig().exact_chunks is False
    # And the flag turns exact chunks on
    config = parse_server_config([
        "model", "--enable-context-reuse", "--prefix-warmup-dir", "state",
        "--prefix-warmup-exact-chunks"
    ])
    assert config.api.prefix_warmup.exact_chunks is True


def test_warmup_request_checks_reclaimed_pages_while_holding_its_lease(
        tmp_path, monkeypatch):
    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    llm = _WarmupLLM(_prefix_tokens(1))
    counter = SimpleNamespace(reclaimed_base_kv_pages=5)
    llm.get_context_cache_metrics = lambda: counter
    config = ApiConfig(prefix_warmup=PrefixWarmupConfig(
        state_dir=str(tmp_path), idle_seconds=0.0))

    async def exercise():
        client = engine_client_module.EngineClient(llm, config)
        llm.client = client
        # Given the cache reclaimed pages since the previous request's count
        with pytest.raises(warmup_module.CacheReclaimed):
            await client._run_warmup_request(list(range(10)), "tools", False,
                                             None, 3)
        refused = len(llm.completed)
        # When the count is unchanged, the request runs and returns the count read before its lease is released
        after = await client._run_warmup_request(list(range(10)), "tools",
                                                 False, None, 5)
        await client.close()
        return refused, after

    refused, after = asyncio.run(exercise())
    # Then the evicted case sends no request
    assert refused == 0
    assert after == 5
    assert len(llm.completed) == 1


def test_warmup_request_reports_a_previous_chunk_that_was_not_kept(
        tmp_path, monkeypatch):
    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    llm = _WarmupLLM(_prefix_tokens(2))
    complete = llm._complete_prepared_request

    # Given a cache that dropped the previous request's publication within that request
    def run(request, params, tool_config, **kwargs):
        complete(request, params, tool_config, **kwargs)
        return SimpleNamespace(reused_prompt_tokens=0)

    llm._complete_prepared_request = run
    config = ApiConfig(prefix_warmup=PrefixWarmupConfig(
        state_dir=str(tmp_path), idle_seconds=0.0))

    async def exercise():
        client = engine_client_module.EngineClient(llm, config)
        llm.client = client
        # When the next request expected 256 cached tokens
        with pytest.raises(warmup_module.CachePublicationLost):
            await client._run_warmup_request(list(range(3 * PAGE_TOKENS)),
                                             "tools", False, None, None,
                                             2 * PAGE_TOKENS)
        # And one replayed page is not a loss
        assert await client._run_warmup_request(list(range(2 * PAGE_TOKENS)),
                                                "tools", False, None, None,
                                                PAGE_TOKENS) is None
        # Then the warm-up hears it; a first request expects none
        assert await client._run_warmup_request(list(range(PAGE_TOKENS)),
                                                "tools", False) is None
        await client.close()

    asyncio.run(exercise())


def test_an_obsolete_attempt_leaves_the_waiters_of_a_requeued_prefix(tmp_path):
    engine = _FakeEngine(_prefix_tokens(2))
    seen = {}

    async def exercise():
        warmup = _warmup(tmp_path, engine, max_prefixes=1, chunk_pages=1)
        a = [{"role": "system", "content": "a"}]
        b = [{"role": "system", "content": "b"}]
        key = warmup.request(_template(a))

        # Given A displaced by B after A's first request, then queued again with a waiter
        async def requeue(count):
            if count == 1:
                warmup.request(_template(b))
                warmup.request(_template(a))
                seen["waiter"] = asyncio.ensure_future(warmup.wait_warmed(key))
                await asyncio.sleep(0)

        engine.after_chunk = requeue
        warmup.start()
        await asyncio.sleep(0)
        # When the first attempt at A stops
        outcome = await asyncio.wait_for(seen_waiter(seen), 2)
        await warmup.stop()
        return outcome

    async def seen_waiter(state):
        while "waiter" not in state:
            await asyncio.sleep(0)
        return await state["waiter"]

    # Then the new A's waiter hears the outcome of the new A
    assert asyncio.run(exercise()) == warmup_module.WARMED


def test_a_cache_that_drops_warm_up_publications_fails_the_prefix_at_once(
        tmp_path):
    engine = _FakeEngine(_prefix_tokens(3))

    async def lost(token_ids,
                   lora_name,
                   pin,
                   exact=None,
                   reclaims=None,
                   cached_tokens=0):
        await engine.run_chunk(token_ids, lora_name, pin, exact, reclaims,
                               cached_tokens)
        if cached_tokens:
            raise warmup_module.CachePublicationLost()

    async def exercise():
        warmup = PrefixWarmup(PrefixWarmupConfig(state_dir=str(tmp_path),
                                                 idle_seconds=0.0,
                                                 chunk_pages=1),
                              ids_for=engine.ids_for,
                              run_chunk=lost,
                              busy=lambda: False)
        # Given a cache that keeps no warm-up publication
        key = warmup.request(_template([_SYSTEM]))
        warmup.start()
        outcome = await asyncio.wait_for(warmup.wait_warmed(key), 2)
        await warmup.stop()
        return outcome, warmup.status()

    outcome, status = asyncio.run(exercise())
    # Then the prefix fails after its second request instead of growing every retry
    assert outcome == warmup_module.FAILED
    assert "did not keep" in status["last_error"]
    assert [length for length, _, _ in engine.chunks
            ] == [PAGE_TOKENS, 2 * PAGE_TOKENS]


def test_warmup_request_reports_a_publication_the_record_limit_discarded(
        tmp_path, monkeypatch):
    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    llm = _WarmupLLM(_prefix_tokens(1))
    counts = SimpleNamespace(evicted_records=0, discarded_publications=0)
    llm.get_context_cache_metrics = lambda: counts
    complete = llm._complete_prepared_request

    # Given a record limit that discards the warm-up's own publication
    def run(request, params, tool_config, **kwargs):
        complete(request, params, tool_config, **kwargs)
        counts.discarded_publications += 1

    llm._complete_prepared_request = run
    config = ApiConfig(prefix_warmup=PrefixWarmupConfig(
        state_dir=str(tmp_path), idle_seconds=0.0))

    async def exercise():
        client = engine_client_module.EngineClient(llm, config)
        llm.client = client
        # When its only (pinned) request runs
        with pytest.raises(warmup_module.CachePublicationLost):
            await client._run_warmup_request(list(range(PAGE_TOKENS + 3)),
                                             "tools", True)
        await client.close()

    # Then the warm-up does not count the prefix as warmed
    asyncio.run(exercise())


def test_warmup_request_reports_a_publication_skipped_for_want_of_a_snapshot(
        tmp_path, monkeypatch):
    monkeypatch.setattr(engine_client_module, "_capabilities_for",
                        _capabilities)
    llm = _WarmupLLM(_prefix_tokens(1))
    counts = SimpleNamespace(evicted_records=0,
                             discarded_publications=0,
                             hybrid_snapshot_pressure_skips=0)
    llm.get_context_cache_metrics = lambda: counts
    complete = llm._complete_prepared_request

    # Given a snapshot pool with no free snapshot for the warm-up's endpoint
    def run(request, params, tool_config, **kwargs):
        complete(request, params, tool_config, **kwargs)
        counts.hybrid_snapshot_pressure_skips += 1

    llm._complete_prepared_request = run
    config = ApiConfig(prefix_warmup=PrefixWarmupConfig(
        state_dir=str(tmp_path), idle_seconds=0.0))

    async def exercise():
        client = engine_client_module.EngineClient(llm, config)
        llm.client = client
        # When its only (pinned) request runs without publishing
        with pytest.raises(warmup_module.CachePublicationLost):
            await client._run_warmup_request(list(range(PAGE_TOKENS + 3)),
                                             "tools", True)
        await client.close()

    # Then the warm-up does not count the prefix as warmed
    asyncio.run(exercise())


@pytest.mark.parametrize("config, speculative, expected", [
    ({}, False, False),
    ({
        "num_linear_attn_layers": 18
    }, False, True),
    ({
        "num_linear_attn_layers": 0,
        "num_conv_only_layers": 10
    }, False, True),
    ({
        "num_linear_attn_layers": 18
    }, True, False),
])
def test_prompts_of_any_length_are_reused_only_from_snapshots_without_speculation(
        config, speculative, expected):
    # Given an engine config with (or without) snapshot-backed base state
    # When the server classifies the deployment
    # Then convolution-only bases (LFM2) count too, and speculative
    # deployments, which publish only past the first page, do not
    assert _restores_exact_lengths(config, speculative) is expected


def test_a_named_system_message_is_part_of_the_prefix():
    plain = _template([{"role": "system", "content": "Be brief."}])
    named = _template([{
        "role": "system",
        "content": "Be brief.",
        "name": "house"
    }])
    assert named.messages == [{
        "role": "system",
        "content": "Be brief.",
        "name": "house"
    }]
    assert named.key() != plain.key()
