# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""OpenAI-compatible tool request validation and output parsing.

The public data structures follow the OpenAI tool-calling API shape.
"""

import ast
import copy
import json
import logging
import math
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ..runtime.engine_layout import runtime_config_path
from .reasoning import REASONING_PARSERS

logger = logging.getLogger("edgellm.server.parsing")


@dataclass
class ToolConfig:
    """Validated tool fields of one request.

    ``tools`` are rendered into the chat template. ``known_tools`` are never
    rendered (the model is expected to know them already, e.g. from a LoRA
    adapter) but their calls are parsed, typed and authorized exactly like
    calls to ``tools``.
    """

    tools: List[Dict[str, Any]] = field(default_factory=list)
    tool_choice: str = "none"
    forced_name: Optional[str] = None
    parallel_tool_calls: bool = True
    known_tools: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def callable_tools(self) -> List[Dict[str, Any]]:
        return self.tools + self.known_tools

    @property
    def parse_output(self) -> bool:
        return bool(self.callable_tools) and self.tool_choice != "none"

    @property
    def render_tool_choice(self) -> str:
        """The ``tool_choice`` mode the chat template sees.

        Must not depend on ``known_tools``, so that the prompt (and its
        prefix-cache key) is a function of the rendered ``tools`` only.
        """
        if self.tool_choice == "auto" and not self.tools:
            return "none"
        return self.tool_choice

    @property
    def names(self) -> set[str]:
        return {
            tool["function"]["name"]
            for tool in self.callable_tools
            if isinstance(tool.get("function"), dict)
        }


class ToolRequestError(ValueError):
    """Invalid tool fields in a request; ``param`` names the request field."""

    def __init__(self, message: str, param: str = "tools") -> None:
        super().__init__(message)
        self.param = param


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str

    def to_openai(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }


@dataclass
class ParsedAssistantOutput:
    events: List[Dict[str, Any]]
    malformed: bool = False

    @property
    def content(self) -> str:
        return "".join(e["text"] for e in self.events
                       if e["type"] == "content")

    @property
    def reasoning(self) -> str:
        return "".join(e["text"] for e in self.events
                       if e["type"] == "reasoning")

    @property
    def tool_calls(self) -> List[ToolCall]:
        return [
            e["tool_call"] for e in self.events if e["type"] == "tool_call"
        ]


def validate_tool_request(
    messages: Sequence[Dict[str, Any]],
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    parallel_tool_calls: bool = True,
    known_tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> ToolConfig:
    """Validate OpenAI-style tool fields and message links.

    Raises ToolRequestError (a ValueError) whose ``param`` is ``known_tools``
    for problems in that field and ``tools`` otherwise.
    """
    tool_list = _tool_array(tools, "tools")
    known_list = _tool_array(known_tools, "known_tools")

    names = _validate_tools(tool_list)
    known_names = _validate_tools(known_list, "known_tools")
    both = sorted(names & known_names)
    if both:
        raise ToolRequestError(
            "Tool names in both 'tools' and 'known_tools': " + ", ".join(both),
            param="known_tools")
    choice, forced_name = _validate_tool_choice(tool_choice,
                                                names | known_names,
                                                tool_list + known_list)
    _validate_tool_messages(messages)
    if not isinstance(parallel_tool_calls, bool):
        raise ToolRequestError("'parallel_tool_calls' must be a boolean")
    return ToolConfig(tools=tool_list,
                      tool_choice=choice,
                      forced_name=forced_name,
                      parallel_tool_calls=parallel_tool_calls,
                      known_tools=known_list)


def _tool_array(value: Optional[Sequence[Dict[str, Any]]],
                param: str) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    raise ToolRequestError(f"'{param}' must be an array", param=param)


def parse_assistant_output(
        text: str,
        tool_config: ToolConfig,
        model_dir: str,
        tool_parser: str = "auto",
        reasoning_parser: str = "none",
        reasoning_open: Optional[bool] = None) -> ParsedAssistantOutput:
    """Parse model text into ordered content, reasoning, and tool-call events.

    ``reasoning_open`` says whether the prompt left generation inside a
    reasoning span (``ReasoningParser.prompt_opens_reasoning``).
    """
    if not tool_config.parse_output:
        return ParsedAssistantOutput(
            _split_reasoning_events(text,
                                    reasoning_parser,
                                    model_dir,
                                    allow_implicit=True,
                                    starts_open=reasoning_open))

    parser = _select_parser(model_dir, tool_parser)
    reasoning = REASONING_PARSERS.resolve(reasoning_parser, model_dir)
    if reasoning is not None and reasoning.precedes_tool_calls:
        thought, content = reasoning.extract(text, starts_open=reasoning_open)
        events, malformed = parser.parse(content or "", tool_config)
        if thought:
            events = [{"type": "reasoning", "text": thought}] + events
        return ParsedAssistantOutput(events, malformed=malformed)
    events, malformed = parser.parse(text, tool_config)
    expanded: List[Dict[str, Any]] = []
    for index, event in enumerate(events):
        if event["type"] == "content":
            expanded.extend(
                _split_reasoning_events(
                    event["text"],
                    reasoning_parser,
                    model_dir,
                    allow_implicit=(index == 0 and reasoning is not None
                                    and reasoning.always_enabled)))
        else:
            expanded.append(event)
    return ParsedAssistantOutput(expanded, malformed=malformed)


def inject_tool_requirement(
    messages: List[Dict[str, Any]],
    tool_config: ToolConfig,
) -> List[Dict[str, Any]]:
    """Put OpenAI required/forced choice semantics in the model system turn.

    Several provider templates (Gemma 4 among them) render the tool
    declarations but ignore the ``tool_choice`` Jinja variable, which makes
    ``required`` silently advisory. State the constraint at system priority
    without mutating caller-owned messages.
    """
    if tool_config.forced_name:
        instruction = (
            f"For this turn, you must call the declared tool "
            f"{tool_config.forced_name} exactly once. Do not answer with prose "
            "instead of that tool call.")
    elif tool_config.tool_choice == "required":
        count = ("at least one"
                 if tool_config.parallel_tool_calls else "exactly one")
        instruction = (
            f"For this turn, you must call {count} of the declared tools. "
            "Do not answer with prose instead of a tool call.")
    else:
        return messages

    result = copy.deepcopy(messages)
    if result and result[0].get("role") in {"system", "developer"}:
        content = result[0].get("content")
        if isinstance(content, str):
            result[0]["content"] = content.rstrip() + "\n\n" + instruction
            return result
        if isinstance(content, list):
            content.append({"type": "text", "text": instruction})
            return result
    result.insert(0, {"role": "system", "content": instruction})
    return result


def _validate_tools(tools: Sequence[Dict[str, Any]],
                    param: str = "tools") -> set[str]:
    names: set[str] = set()

    def fail(message: str) -> ToolRequestError:
        return ToolRequestError(message, param=param)

    for idx, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise fail(f"{param}[{idx}] must be an object")
        if tool.get("type") != "function":
            raise fail(f"{param}[{idx}].type must be 'function'")
        function = tool.get("function")
        if not isinstance(function, dict):
            raise fail(f"{param}[{idx}].function must be an object")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise fail(f"{param}[{idx}].function.name must be a string")
        if name in names:
            raise fail(f"Duplicate tool name: {name}")
        names.add(name)
        desc = function.get("description")
        if desc is not None and not isinstance(desc, str):
            raise fail(f"{param}[{idx}].function.description must be a string")
        params = function.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise fail(f"{param}[{idx}].function.parameters must be an object")
        strict = function.get("strict")
        if strict is not None and not isinstance(strict, bool):
            raise fail(f"{param}[{idx}].function.strict must be a bool")
    return names


def _validate_tool_choice(
        tool_choice: Optional[Union[str, Dict[str, Any]]], names: set[str],
        tools: Sequence[Dict[str, Any]]) -> Tuple[str, Optional[str]]:
    if tool_choice is None:
        return ("auto" if tools else "none"), None
    if isinstance(tool_choice, str):
        if tool_choice in {"auto", "none", "required"}:
            if tool_choice in {"auto", "required"} and not tools:
                raise ValueError("'tool_choice' requires at least one tool")
            return tool_choice, None
        if tool_choice not in names:
            raise ValueError(f"Unknown forced tool name: {tool_choice}")
        return "function", tool_choice
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") != "function":
            raise ValueError("tool_choice.type must be 'function'")
        function = tool_choice.get("function")
        if not isinstance(function, dict):
            raise ValueError("tool_choice.function must be an object")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("tool_choice.function.name must be a string")
        if name not in names:
            raise ValueError(f"Unknown forced tool name: {name}")
        return "function", name
    raise ValueError(
        "'tool_choice' must be 'auto', 'none', 'required', or a function choice"
    )


def _validate_tool_messages(messages: Sequence[Dict[str, Any]]) -> None:
    seen: set[str] = set()
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{idx}] must be an object")
        role = msg.get("role")
        if role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            if not isinstance(tool_calls, list):
                raise ValueError(
                    f"messages[{idx}].tool_calls must be an array")
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    raise ValueError(
                        f"messages[{idx}].tool_calls entries must be objects")
                tc_id = tc.get("id")
                if not isinstance(tc_id, str) or not tc_id:
                    raise ValueError(
                        f"messages[{idx}].tool_calls[].id must be a string")
                function = tc.get("function")
                if not isinstance(function, dict):
                    raise ValueError(
                        f"messages[{idx}].tool_calls[].function must be an object"
                    )
                name = function.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError(
                        f"messages[{idx}].tool_calls[].function.name must be a string"
                    )
                seen.add(tc_id)
        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            if not isinstance(tc_id, str) or not tc_id:
                raise ValueError(
                    f"messages[{idx}].tool_call_id must be a string")
            if tc_id not in seen:
                raise ValueError(f"Dangling tool_call_id: {tc_id}")
            content = msg.get("content", "")
            if content is not None and not isinstance(content,
                                                      (str, dict, list)):
                raise ValueError(
                    f"messages[{idx}].content must be text or JSON")


def _split_reasoning_events(
        text: str,
        parser_name: str,
        model_dir: str,
        *,
        allow_implicit: bool,
        starts_open: Optional[bool] = None) -> List[Dict[str, Any]]:
    parser = REASONING_PARSERS.resolve(parser_name, model_dir)
    if parser is None:
        return [{"type": "content", "text": text}]
    if (not allow_implicit and parser.start_token not in text
            and parser.end_token not in text):
        return [{"type": "content", "text": text}]
    reasoning, content = parser.extract(text, starts_open=starts_open)
    events: List[Dict[str, Any]] = []
    if reasoning:
        events.append({"type": "reasoning", "text": reasoning})
    if content:
        events.append({"type": "content", "text": content})
    return events or [{"type": "content", "text": ""}]


@dataclass(frozen=True)
class _MarkerFamily:
    """One tool-call wrapper format understood by the generic parser.

    Single source of truth for the whole-text regexes derived below and for
    the streaming parser's marker matching; deriving both from this table
    keeps the non-streaming and streaming paths from drifting apart.
    """

    opens: Tuple[str, ...]
    closes: Tuple[str, ...]
    open_is_prefix: bool = False  # Open token extends to the next '>' (<function=NAME>).
    close_optional: bool = False  # End of output also terminates the block.
    strippable: bool = True  # Participates in _strip_tool_tags.


_MARKER_FAMILIES: Tuple[_MarkerFamily, ...] = (
    _MarkerFamily(("<tool_call>", ), ("</tool_call>", )),
    _MarkerFamily(("<|tool_call_start|>", ), ("<|tool_call_end|>", )),
    _MarkerFamily(("<tool_calls>", ), ("</tool_calls>", )),
    _MarkerFamily(("<toolcall>", ), ("</toolcall>", )),
    _MarkerFamily(("<toolcalls>", ), ("</toolcalls>", )),
    _MarkerFamily(("<function_call>", ), ("</function_call>", )),
    _MarkerFamily(("<function_calls>", ), ("</function_calls>", )),
    _MarkerFamily(("<atem:function_calls>", ), ("</atem:function_calls>", )),
    _MarkerFamily(("<function=", ), ("</function>", ),
                  open_is_prefix=True,
                  strippable=False),
    _MarkerFamily(("[TOOL_CALL]", "[TOOL_CALLS]"),
                  ("[/TOOL_CALL]", "[/TOOL_CALLS]"),
                  close_optional=True),
)


def _alternation(tokens: Sequence[str]) -> str:
    escaped = [re.escape(token) for token in tokens]
    return escaped[0] if len(escaped) == 1 else "(?:" + "|".join(escaped) + ")"


def _family_block_regex(family: _MarkerFamily) -> str:
    open_re = (re.escape(family.opens[0]) + r"[^>]+>"
               if family.open_is_prefix else _alternation(family.opens))
    close_alternatives = [re.escape(token) for token in family.closes]
    if family.close_optional:
        close_alternatives.append("$")
    close_re = (close_alternatives[0] if len(close_alternatives) == 1 else
                "(?:" + "|".join(close_alternatives) + ")")
    return open_re + ".*?" + close_re


def _family_strip_regex(family: _MarkerFamily) -> re.Pattern:
    close_re = _alternation(family.closes)
    if family.close_optional:
        close_re = "(?:" + close_re + ")?"
    return re.compile(
        "^" + _alternation(family.opens) + r"\s*(.*?)\s*" + close_re + "$",
        re.S)


_STRIP_TAG_PATTERNS = tuple(
    _family_strip_regex(family) for family in _MARKER_FAMILIES
    if family.strippable)

_OPEN_TOKENS: Tuple[str, ...] = tuple(token for family in _MARKER_FAMILIES
                                      for token in family.opens)


def _longest_partial_token(buffer: str, tokens: Sequence[str]) -> int:
    """Length of the longest buffer suffix that is a proper prefix of a token.

    That many trailing characters may still grow into a full marker and must
    be held back; a complete-token suffix returns 0 (finding complete markers
    is the marker search's job, not hold-back's).
    """
    limit = min(len(buffer), max(len(token) for token in tokens) - 1)
    for length in range(limit, 0, -1):
        tail = buffer[len(buffer) - length:]
        for token in tokens:
            if length < len(token) and token.startswith(tail):
                return length
    return 0


_JSON_WS = " \t\n\r"
_ESCAPABLE = '"\\/bfnrtu'
_LITERALS = {"t": "true", "f": "false", "n": "null"}


class _JsonScanner:
    """Char-by-char strict scanner for one JSON container value (RAW mode).

    Finds where the arguments value ends (wrapper bytes must not leak into
    the emitted arguments) and validates the strict-JSON dialect. ``push``
    returns "ok", "done" (char closes the top-level container), or "error".
    ``confirmed`` flips at the first key's value start -- the earliest point
    the dialect is known; waiting for a complete key-value pair would defer
    a single long-string argument to the end.
    """

    def __init__(self) -> None:
        self._stack: List[str] = []
        self._state = "value"
        self._string_is_key = False
        self._escape = False
        self._hex_left = 0
        self._literal = ""
        self._literal_pos = 0
        self._num_state = ""
        self.confirmed = False
        self.done = False

    def push(self, ch: str) -> str:
        if self.done:
            return "error"
        if self._state == "in_string":
            return self._push_string(ch)
        if self._state == "in_number":
            return self._push_number(ch)
        if self._state == "in_literal":
            expected = self._literal[self._literal_pos]
            if ch != expected:
                return "error"
            self._literal_pos += 1
            if self._literal_pos == len(self._literal):
                self._state = "after_value"
            return "ok"
        return self._push_structural(ch)

    def _push_string(self, ch: str) -> str:
        if self._hex_left:
            if ch not in "0123456789abcdefABCDEF":
                return "error"
            self._hex_left -= 1
            return "ok"
        if self._escape:
            if ch not in _ESCAPABLE:
                return "error"
            self._escape = False
            if ch == "u":
                self._hex_left = 4
            return "ok"
        if ch == "\\":
            self._escape = True
            return "ok"
        if ch == '"':
            self._state = "colon" if self._string_is_key else "after_value"
            return "ok"
        if ch < " ":
            return "error"
        return "ok"

    def _push_structural(self, ch: str) -> str:
        if ch in _JSON_WS:
            return "ok"
        if self._state in ("value", "array_first"):
            if self._state == "array_first" and ch == "]":
                return self._close("[")
            return self._start_value(ch)
        if self._state in ("key_first", "key_required"):
            if ch == '"':
                self._state = "in_string"
                self._string_is_key = True
                return "ok"
            if self._state == "key_first" and ch == "}":
                return self._close("{")
            return "error"
        if self._state == "colon":
            if ch == ":":
                self._state = "value"
                return "ok"
            return "error"
        if self._state == "after_value":
            if ch == ",":
                self._state = ("key_required"
                               if self._stack[-1] == "{" else "value")
                return "ok"
            if ch == "}":
                return self._close("{")
            if ch == "]":
                return self._close("[")
            return "error"
        return "error"

    def _start_value(self, ch: str) -> str:
        # A top-level value start is the earliest point the dialect is known.
        if ch == "{":
            self._confirm()
            self._stack.append("{")
            self._state = "key_first"
            return "ok"
        if ch == "[":
            self._confirm()
            self._stack.append("[")
            self._state = "array_first"
            return "ok"
        if not self._stack:
            return "error"  # Scalar arguments are not a RAW-mode payload.
        if ch == '"':
            self._confirm()
            self._state = "in_string"
            self._string_is_key = False
            return "ok"
        if ch in "-0123456789":
            self._confirm()
            self._state = "in_number"
            self._num_state = ("int_start" if ch == "-" else
                               "int_zero" if ch == "0" else "int")
            return "ok"
        if ch in _LITERALS:
            self._confirm()
            self._state = "in_literal"
            self._literal = _LITERALS[ch]
            self._literal_pos = 1
            return "ok"
        return "error"

    def _push_number(self, ch: str) -> str:
        if ch in _JSON_WS or ch in ",}]":
            if self._num_state in ("int_zero", "int", "frac", "exp"):
                self._state = "after_value"
                return self._push_structural(ch)
            return "error"
        num = self._num_state
        if num == "int_start":
            self._num_state = "int_zero" if ch == "0" else "int"
            return "ok" if ch in "0123456789" else "error"
        if num == "int_zero":
            if ch == ".":
                self._num_state = "frac_start"
            elif ch in "eE":
                self._num_state = "exp_start"
            else:
                return "error"
            return "ok"
        if num == "int":
            if ch == ".":
                self._num_state = "frac_start"
            elif ch in "eE":
                self._num_state = "exp_start"
            elif ch not in "0123456789":
                return "error"
            return "ok"
        if num in ("frac_start", "frac"):
            if ch in "0123456789":
                self._num_state = "frac"
            elif num == "frac" and ch in "eE":
                self._num_state = "exp_start"
            else:
                return "error"
            return "ok"
        if num == "exp_start" and ch in "+-":
            self._num_state = "exp_sign"
            return "ok"
        if ch in "0123456789":  # exp_start / exp_sign / exp
            self._num_state = "exp"
            return "ok"
        return "error"

    def _confirm(self) -> None:
        if not self.confirmed and len(self._stack) == 1:
            self.confirmed = True

    def _close(self, expected: str) -> str:
        if not self._stack or self._stack[-1] != expected:
            return "error"
        self._stack.pop()
        if not self._stack:
            self.done = True
            self.confirmed = True  # {} / [] close without any value start.
            return "done"
        self._state = "after_value"
        return "ok"


class _GenericToolParser:

    _BLOCK_RE = re.compile(
        "(" +
        "|".join(_family_block_regex(family)
                 for family in _MARKER_FAMILIES) + ")", re.S)

    def stream(self, tool_config: ToolConfig) -> "StreamingToolParser":
        """Create independent streaming state for one response."""
        return StreamingToolParser(self, tool_config)

    def parse(self, text: str,
              tool_config: ToolConfig) -> Tuple[List[Dict[str, Any]], bool]:
        events: List[Dict[str, Any]] = []
        malformed = False
        pos = 0
        matched = False
        for match in self._BLOCK_RE.finditer(text):
            matched = True
            if match.start() > pos:
                events.append({
                    "type": "content",
                    "text": text[pos:match.start()]
                })
            calls = _parse_tool_block(match.group(0), tool_config)
            if calls:
                events.extend({
                    "type": "tool_call",
                    "tool_call": c
                } for c in calls)
            else:
                malformed = True
                events.append({"type": "content", "text": match.group(0)})
            pos = match.end()
        if pos < len(text):
            events.append({"type": "content", "text": text[pos:]})
        if matched:
            return events, malformed

        calls = _parse_tool_block(text, tool_config)
        if calls:
            return ([{
                "type": "tool_call",
                "tool_call": c
            } for c in calls], False)
        return [{"type": "content", "text": text}], False


class ToolProtocolError(ValueError):
    """A recognized tool turn that cannot safely produce an executable call.

    ``reason`` is one of ``malformed``, ``unauthorized``, ``incomplete`` or
    ``decode_failed``. The message never quotes model output.
    """

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__("The model generated an invalid tool call.")


class _Gemma4ToolParser:
    """Gemma 4 native tool grammar.

    Calls are ``call:NAME{key:value,...}`` with ``<|"|>``-delimited strings,
    either wrapped in ``<|tool_call>...<tool_call|>`` anywhere in the output
    or bare at the very start of the turn. Recognized protocol never turns
    back into content: malformed, unauthorized or unterminated calls raise
    ToolProtocolError, and prose following a valid call is dropped.
    """

    BLOCK_OPENER = "<|tool_call>"
    BLOCK_CLOSER = "<tool_call|>"
    BARE_PREFIX = "call:"

    _CALL_RE = re.compile(
        r"^call:(?P<name>[A-Za-z0-9_-]+)"
        r"(?P<arguments>\{.*\})$",
        re.S,
    )
    _CALL_PREFIX_RE = re.compile(
        r"^\s*call:[A-Za-z0-9_-]+(?P<arguments>\{)",
        re.S,
    )

    def stream(
        self, tool_config: ToolConfig, strip_tokens: Sequence[str] = ()
    ) -> "_Gemma4StreamingParser":
        return _Gemma4StreamingParser(
            _Gemma4EventParser(self, tool_config, strip_tokens))

    def stream_events(
        self, tool_config: ToolConfig, strip_tokens: Sequence[str] = ()
    ) -> "_Gemma4EventParser":
        return _Gemma4EventParser(self, tool_config, strip_tokens)

    def parse(self, text: str,
              tool_config: ToolConfig) -> Tuple[List[Dict[str, Any]], bool]:
        stream = self.stream_events(tool_config)
        return stream.feed(text) + stream.finish(), False


def partial_marker_len(text: str, markers: Sequence[str]) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of one
    of ``markers``: the span a streaming splitter must hold back because the
    next delta may complete a marker."""
    best = 0
    for marker in markers:
        for size in range(min(len(text), len(marker) - 1), best, -1):
            if text.endswith(marker[:size]):
                best = size
                break
    return best


def _strip_tokens(text: str, tokens: Sequence[str]) -> str:
    for token in tokens:
        text = text.replace(token, "")
    return text


def _content_event(text: str) -> Dict[str, Any]:
    return {"type": "content", "text": text}


_GEMMA4_SYNTAX_STOP = re.compile(r'[<"]')
_GEMMA4_JSON_STRING_STOP = re.compile(r'["\\]')


class _Gemma4EventParser:
    """Releases content as soon as it can no longer become a tool call.

    Block form may appear anywhere: content streams up to the opener, the
    block is buffered to its closer. The bare form is only recognised at the
    very start, so nothing is released until the first non-blank text rules it
    out; once seen, the output is buffered until generation finishes, only the
    first complete call is returned, and following prose is dropped. Prose
    emitted before a block opener cannot be retracted without buffering
    ordinary conversation.
    """

    def __init__(self, parser: _Gemma4ToolParser, tool_config: ToolConfig,
                 strip_tokens: Sequence[str]):
        self._tool_config = tool_config
        self._strip_tokens = tuple(strip_tokens)
        self._opener = parser.BLOCK_OPENER
        self._closer = parser.BLOCK_CLOSER
        self._bare_prefix = parser.BARE_PREFIX
        self._scan_markers = (self._opener, ) + self._strip_tokens
        self._buf = ""
        self._at_start = True
        self._in_block = False
        self._bare = False
        self._done = False
        self._in_protocol = False
        self._error: Optional[ToolProtocolError] = None
        # Closer search state inside a block, kept across deltas so each
        # character is scanned once.
        self._scan_pos = 0
        self._scan_quote: Optional[str] = None

    def feed(self, text: str) -> List[Dict[str, Any]]:
        if self._error is not None:
            raise self._error
        if self._done:
            return []
        self._buf += text
        events: List[Dict[str, Any]] = []
        if self._bare:
            return []
        while self._buf:
            if self._in_block:
                idx = self._find_closer()
                if idx == -1:
                    break
                end = idx + len(self._closer)
                try:
                    events.append(self._block_event(self._buf[:end]))
                except ToolProtocolError as exc:
                    self._fail(exc)
                self._buf = self._buf[end:]
                self._in_block = False
                continue
            if self._at_start:
                head = self._buf.lstrip()
                stripped = next((token for token in self._strip_tokens
                                 if head.startswith(token)), None)
                if stripped is not None:
                    self._buf = (self._buf[:len(self._buf) - len(head)] +
                                 head[len(stripped):])
                    continue
                if any(token.startswith(head) for token in self._strip_tokens):
                    break
                if head.startswith(self._bare_prefix):
                    self._bare = True
                    self._in_protocol = True
                    break
                if self._bare_prefix.startswith(head):
                    break
                self._at_start = False
            idx, marker = self._earliest_marker()
            if marker is None:
                hold = partial_marker_len(self._buf, self._scan_markers)
                release = self._buf[:len(self._buf) - hold]
                if release and not self._in_protocol:
                    events.append(_content_event(release))
                self._buf = self._buf[len(release):]
                break
            if idx > 0 and not self._in_protocol:
                events.append(_content_event(self._buf[:idx]))
            if marker == self._opener:
                self._buf = self._buf[idx:]
                self._in_block = True
                self._in_protocol = True
                self._scan_pos = len(self._opener)
                self._scan_quote = None
            else:
                self._buf = self._buf[idx + len(marker):]
        return events

    def finish(self) -> List[Dict[str, Any]]:
        if self._error is not None:
            raise self._error
        if self._bare and not self._done:
            events = self._bare_progress()
            if events:
                return events
        buf, self._buf = self._buf, ""
        if self._done:
            return []
        text = _strip_tokens(buf, self._strip_tokens)
        self._done = True
        if self._bare or self._in_block:
            self._fail(ToolProtocolError("incomplete"))
        if self._in_protocol:
            return []
        return [_content_event(text)] if text else []

    def _bare_progress(self) -> List[Dict[str, Any]]:
        try:
            call = _parse_gemma4_call_prefix(
                _strip_tokens(self._buf, self._strip_tokens),
                self._tool_config)
        except ToolProtocolError as exc:
            self._fail(exc)
        if call is None:
            return []
        self._done = True
        self._buf = ""
        return [{"type": "tool_call", "tool_call": call}]

    def _fail(self, error: ToolProtocolError) -> None:
        self._error = error
        self._buf = ""
        raise error

    def _find_closer(self) -> int:
        """Index of the block closer outside string tokens, or -1 until it
        arrives. Same string rules as _gemma4_unquoted_chars."""
        text, i, quote = self._buf, self._scan_pos, self._scan_quote
        delimiter, closer, n = '<|"|>', self._closer, len(self._buf)
        found = -1
        while i < n:
            if quote == delimiter:
                j = text.find(delimiter, i)
                if j == -1:
                    # Rescan a delimiter that the next delta may complete.
                    i = max(i, n - len(delimiter) + 1)
                    break
                quote, i = None, j + len(delimiter)
                continue
            match = (_GEMMA4_JSON_STRING_STOP
                     if quote == '"' else _GEMMA4_SYNTAX_STOP).search(text, i)
            if match is None:
                i = n
                break
            j = match.start()
            if quote == '"':
                if text[j] == "\\":
                    if j + 1 >= n:
                        i = j
                        break
                    i = j + 2
                else:
                    quote, i = None, j + 1
                continue
            if text[j] == '"':
                quote, i = '"', j + 1
            elif text.startswith(delimiter, j):
                quote, i = delimiter, j + len(delimiter)
            elif text.startswith(closer, j):
                found = i = j
                break
            elif n - j < len(closer) and (delimiter.startswith(text[j:])
                                          or closer.startswith(text[j:])):
                i = j
                break
            else:
                i = j + 1
        self._scan_pos, self._scan_quote = i, quote
        return found

    def _earliest_marker(self) -> Tuple[int, Optional[str]]:
        best_idx, best = -1, None
        for marker in self._scan_markers:
            idx = self._buf.find(marker)
            if idx != -1 and (best is None or idx < best_idx):
                best_idx, best = idx, marker
        return best_idx, best

    def _block_event(self, block: str) -> Dict[str, Any]:
        block = _strip_tokens(block, self._strip_tokens)
        body = block[len(self._opener):-len(self._closer)]
        call = _parse_gemma4_call(body, self._tool_config)
        return {"type": "tool_call", "tool_call": call}


class _Gemma4StreamingParser:
    """ToolStreamEvent facade over _Gemma4EventParser for the OpenAI stream."""

    def __init__(self, events: _Gemma4EventParser) -> None:
        self._events = events
        self._next_index = 0

    def feed(self, text: str) -> Iterable["ToolStreamEvent"]:
        return self._convert(self._events.feed(text))

    def flush(self) -> Iterable["ToolStreamEvent"]:
        return self._convert(self._events.finish())

    def _convert(self, events: List[Dict[str,
                                         Any]]) -> List["ToolStreamEvent"]:
        out: List[ToolStreamEvent] = []
        for event in events:
            if event["type"] == "content":
                if event["text"]:
                    out.append(ToolStreamEvent("content", event["text"]))
                continue
            call = event["tool_call"]
            index = self._next_index
            self._next_index += 1
            out.append(
                ToolStreamEvent("tool_head",
                                index=index,
                                call_id=call.id,
                                name=call.name))
            if call.arguments:
                out.append(
                    ToolStreamEvent("tool_args", call.arguments, index=index))
            out.append(ToolStreamEvent("tool_done", index=index))
        return out


def _parse_gemma4_call(text: str, tool_config: ToolConfig) -> ToolCall:
    match = _Gemma4ToolParser._CALL_RE.fullmatch(text.strip())
    if match is None:
        raise ToolProtocolError("malformed")
    name = match.group("name")
    if not _tool_name_allowed(name, tool_config):
        raise ToolProtocolError("unauthorized")
    try:
        arguments = _parse_gemma4_object(match.group("arguments"),
                                         _param_types_for(name, tool_config))
    except (ValueError, RecursionError):
        raise ToolProtocolError("malformed") from None
    return ToolCall(id=_new_call_id(),
                    name=name,
                    arguments=_arguments_to_json(arguments))


def _parse_gemma4_call_prefix(
    text: str,
    tool_config: ToolConfig,
) -> Optional[ToolCall]:
    match = _Gemma4ToolParser._CALL_PREFIX_RE.match(text)
    if match is None:
        return None
    start = match.start("arguments")
    end = _gemma4_object_end(text, start)
    if end is None:
        return None
    return _parse_gemma4_call(text[:end], tool_config)


def _gemma4_object_end(text: str, start: int) -> Optional[int]:
    """Return the end of one balanced Gemma object outside string tokens."""
    if start < 0 or start >= len(text) or text[start] != "{":
        return None
    depth = 0
    try:
        for index, char in _gemma4_unquoted_chars(text[start:]):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return start + index + 1
    except ValueError:
        return None
    return None


def _gemma4_unquoted_chars(text: str) -> Iterable[Tuple[int, str]]:
    """Yield syntax outside Gemma-token or JSON strings without decoding it."""
    delimiter = '<|"|>'
    quote: Optional[str] = None
    index = 0
    while index < len(text):
        if quote == '"':
            if text[index] == "\\":
                index += 2
                continue
            if text[index] == '"':
                quote = None
        elif text.startswith(delimiter, index):
            quote = None if quote == delimiter else delimiter
            index += len(delimiter)
            continue
        elif quote is None:
            if text[index] == '"':
                quote = '"'
            else:
                yield index, text[index]
        index += 1
    if quote is not None:
        raise ValueError("Unterminated Gemma tool string")


def _parse_gemma4_object(text: str,
                         parameter_types: Optional[Dict[str,
                                                        str]] = None) -> dict:
    body = text.strip()
    if not (body.startswith("{") and body.endswith("}")):
        raise ValueError("Gemma tool arguments must be an object")
    body = body[1:-1].strip()
    if not body:
        return {}

    result = {}
    for item in _split_gemma4_fields(body):
        key, value = _split_gemma4_key_value(item)
        if key in result:
            raise ValueError("Duplicate Gemma tool argument")
        expected_type = (parameter_types or {}).get(key)
        result[key] = _parse_gemma4_value(value, expected_type)
    return result


def _split_gemma4_fields(text: str) -> List[str]:
    fields = []
    start = 0
    stack = []
    for index, char in _gemma4_unquoted_chars(text):
        if char in "[{":
            stack.append(char)
        elif char in "]}":
            if not stack or stack.pop() != {"]": "[", "}": "{"}[char]:
                raise ValueError("Unbalanced Gemma tool arguments")
        elif char == "," and not stack:
            fields.append(text[start:index].strip())
            start = index + 1
    if stack:
        raise ValueError("Unbalanced Gemma tool arguments")
    fields.append(text[start:].strip())
    if any(not field for field in fields):
        raise ValueError("Empty Gemma tool argument")
    return fields


def _split_gemma4_key_value(field: str) -> Tuple[str, str]:
    for index, char in _gemma4_unquoted_chars(field):
        if char == ":":
            key = field[:index].strip()
            value = field[index + 1:].strip()
            if key.startswith('"'):
                key = json.loads(key)
            elif not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                break
            if not isinstance(key, str) or not value:
                break
            return key, value
    raise ValueError("Invalid Gemma tool argument")


def _reject_non_finite(constant: str) -> float:
    raise ValueError(f"Non-finite tool argument value: {constant}")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Non-finite tool argument value")
    return value


def _parse_gemma4_value(text: str, expected_type: Optional[str] = None) -> Any:
    value = text.strip()
    delimiter = '<|"|>'
    if value.startswith(delimiter) and value.endswith(delimiter):
        inner = value[len(delimiter):-len(delimiter)]
        if len(value) < 2 * len(delimiter) or delimiter in inner:
            raise ValueError("Invalid Gemma tool string")
        return inner
    if value.startswith("{"):
        return _parse_gemma4_object(value)
    if value.startswith("[") and value.endswith("]"):
        body = value[1:-1].strip()
        return ([] if not body else [
            _parse_gemma4_value(item) for item in _split_gemma4_fields(body)
        ])
    if value == "true":
        return True
    if value == "false":
        return False
    if value == "null":
        return None
    try:
        return json.loads(value,
                          parse_constant=_reject_non_finite,
                          parse_float=_finite_float)
    except json.JSONDecodeError:
        if (expected_type == "string"
                and not any(char in value for char in '\"\'{}[]:')
                and delimiter not in value):
            return value
        raise ValueError("Invalid Gemma tool argument value")


class StreamingAssistantOutputParser:
    """Incrementally emit ordered reasoning, content, and tool-call events.

    Event-dict facade over ``StreamingToolParser`` for consumers that want
    complete tool calls (the Anthropic bridge): head/args/done triples are
    assembled into one "tool_call" event, while content and reasoning still
    stream incrementally.
    """

    def __init__(self,
                 tool_config: ToolConfig,
                 model_dir: str,
                 tool_parser: str,
                 reasoning_parser: str,
                 reasoning_open: Optional[bool] = None,
                 *,
                 allow_implicit_reasoning: Optional[bool] = None) -> None:
        parser = _select_parser(model_dir, tool_parser)
        self._tools = parser.stream(
            tool_config) if tool_config.parse_output else None
        reasoning = REASONING_PARSERS.resolve(reasoning_parser, model_dir)
        if reasoning_open is None:
            reasoning_open = allow_implicit_reasoning
        if (reasoning_open is None and tool_config.parse_output
                and not (reasoning is not None and reasoning.always_enabled)):
            reasoning_open = False
        stream_args = ({} if reasoning_open is None else {
            "allow_implicit": reasoning_open
        })
        self._reasoning = reasoning.stream(
            **stream_args) if reasoning else None
        self._reasoning_first = (self._tools is not None
                                 and reasoning is not None
                                 and reasoning.precedes_tool_calls)
        self._calls: Dict[int, ToolCall] = {}

    def feed(self, text: str) -> Iterable[Dict[str, Any]]:
        if self._tools is None:
            yield from self._split_reasoning(text)
            return
        if self._reasoning_first:
            yield from self._tools_after_reasoning(self._reasoning.feed(text))
            return
        yield from self._convert(self._tools.feed(text))

    def flush(self) -> Iterable[Dict[str, Any]]:
        if self._reasoning_first:
            yield from self._tools_after_reasoning(self._reasoning.flush())
            yield from self._convert(self._tools.flush())
            return
        if self._tools is not None:
            yield from self._convert(self._tools.flush())
        if self._reasoning:
            yield from self._reasoning_events(self._reasoning.flush())

    def _tools_after_reasoning(
            self, deltas: Iterable[Any]) -> Iterable[Dict[str, Any]]:
        for delta in deltas:
            if delta.field == "reasoning":
                yield {"type": "reasoning", "text": delta.text}
            else:
                yield from self._convert(self._tools.feed(delta.text))

    def _convert(
            self,
            events: Iterable["ToolStreamEvent"]) -> Iterable[Dict[str, Any]]:
        for event in events:
            if event.kind == "content":
                if self._reasoning_first:
                    if event.text:
                        yield {"type": "content", "text": event.text}
                    continue
                yield from self._split_reasoning(event.text)
            elif event.kind == "tool_head":
                self._calls[event.index] = ToolCall(id=event.call_id,
                                                    name=event.name,
                                                    arguments="")
            elif event.kind == "tool_args":
                self._calls[event.index].arguments += event.text
            elif event.kind == "tool_done":
                if self._reasoning and not self._reasoning_first:
                    yield from self._reasoning_events(self._reasoning.flush())
                yield {
                    "type": "tool_call",
                    "tool_call": self._calls.pop(event.index),
                }

    def _split_reasoning(self, text: str) -> Iterable[Dict[str, Any]]:
        if self._reasoning:
            yield from self._reasoning_events(self._reasoning.feed(text))
        elif text:
            yield {"type": "content", "text": text}

    @staticmethod
    def _reasoning_events(deltas: Iterable[Any]) -> Iterable[Dict[str, Any]]:
        for delta in deltas:
            yield {"type": delta.field, "text": delta.text}


def stream_assistant_output(
    tool_config: ToolConfig,
    model_dir: str,
    tool_parser: str = "auto",
    reasoning_parser: str = "none",
    reasoning_open: Optional[bool] = None,
    *,
    allow_implicit_reasoning: Optional[bool] = None
) -> StreamingAssistantOutputParser:
    """Create incremental parsing state for one assistant response.

    ``reasoning_open`` says whether the prompt leaves generation inside a
    reasoning span; ``None`` uses the parser's default without tools and
    assumes not with tools. ``allow_implicit_reasoning`` is the keyword-only
    spelling of the same value.
    """
    return StreamingAssistantOutputParser(
        tool_config,
        model_dir,
        tool_parser,
        reasoning_parser,
        reasoning_open,
        allow_implicit_reasoning=allow_implicit_reasoning)


class _ToolParserRegistry:

    def __init__(self):
        parser = _GenericToolParser()
        self._parsers = {
            "generic": parser,
            "lfm2": parser,
            "lfm3": parser,
            "hermes": parser,
            "qwen3_xml": parser,
            "nemotron": parser,
            "openai": parser,
            "gemma4": _Gemma4ToolParser(),
        }

    def names(self) -> List[str]:
        return ["auto"] + sorted(self._parsers)

    def get(self, model_dir: str, parser_name: str = "auto"):
        if parser_name == "auto":
            parser_name = _parser_name_for_model(model_dir)
        if parser_name not in self._parsers:
            available = ", ".join(self.names())
            raise KeyError(
                f"unknown tool parser {parser_name!r}; available: {available}")
        return self._parsers[parser_name]


_PARSERS = _ToolParserRegistry()


@dataclass(frozen=True)
class ToolStreamEvent:
    """One StreamingToolParser event; kind is "content", "tool_head",
    "tool_args", or "tool_done". text carries content or an arguments
    fragment."""

    kind: str
    text: str = ""
    index: int = 0
    call_id: str = ""
    name: str = ""


_GATE_CAP = 32
_BRACKET_OPENS = ("[TOOL_CALL]", "[TOOL_CALLS]")


def _gate_verdict(prefix: str) -> str:
    """Classify the opening bytes as "bare", "streaming", or "wait".

    Bare markerless payloads (JSON / pythonic / fenced) are only
    recognizable on complete text, so they take the buffered path.
    """
    stripped = prefix.lstrip()
    if not stripped:
        return "wait" if len(prefix) < _GATE_CAP else "streaming"
    first = stripped[0]
    if first == "{":
        return "bare"
    if first == "`":
        if stripped.startswith("```"):
            return "bare"
        return "wait" if "```".startswith(stripped) else "streaming"
    if first == "[":
        if any(stripped.startswith(token) for token in _BRACKET_OPENS):
            return "streaming"
        if any(token.startswith(stripped) for token in _BRACKET_OPENS):
            return "wait"
        return "bare"
    match = re.match(r"[A-Za-z_]\w*", stripped)
    if match:
        rest = stripped[match.end():].lstrip(" \t")
        if rest.startswith("("):
            return "bare"
        if not rest:
            return "wait" if len(stripped) < _GATE_CAP else "streaming"
    return "streaming"


_PROBE_CAP = 256
_MAX_CLOSE_HOLD = max(
    len(token) for family in _MARKER_FAMILIES for token in family.closes) - 1
# RAW mode accepts only the canonical Hermes/Qwen single-call shape: name
# first, then an *object* arguments value. Arrays go WHOLE -- the whole-text
# path normalizes an empty array to "{}", which streaming cannot foresee.
_RAW_HEAD_RE = re.compile(
    r'^\s*\{\s*"name"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"arguments"\s*:\s*(\{)',
    re.S)
_PARAM_RE = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.S)
_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', re.S)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.S)


class StreamingToolParser:
    """Single-pass incremental splitter of model output into tool events.

    States: "gate" sniffs for bare markerless payloads ("bare" buffers them
    whole); "text" forwards content while holding back a possible partial
    marker; "probe" picks a call's mode before anything is emitted, so every
    degrade to "block" (buffer until close marker) is lossless; "raw" passes
    the arguments bytes through under _JsonScanner, then "raw_tail" swallows
    wrapper bytes ("raw_sink" after a mid-arguments violation); "param"
    emits a
    normalized arguments diff per closed qwen-xml parameter.

    flush() re-parses everything still held back with the whole-text parser,
    so EOF behavior matches the non-streaming path -- except calls whose head
    already streamed and cannot be recalled.
    """

    def __init__(self, whole_text_parser, tool_config: ToolConfig) -> None:
        self._whole = whole_text_parser
        self._config = tool_config
        self._buffer = ""
        self._state = "gate"
        self._next_index = 0
        # Per-call fields; _reset_call clears them between calls.
        self._family: Optional[_MarkerFamily] = None
        self._open_text = ""
        self._name = ""
        self._head_out = False
        self._scanner: Optional[_JsonScanner] = None
        self._args_prefix = ""
        self._raw_consumed = ""
        self._pending = ""
        self._param_types: Dict[str, str] = {}
        self._body = ""
        self._body_pos = 0
        self._acc: Dict[str, Any] = {}
        self._sent = ""
        self._poisoned = False

    def feed(self, text: str) -> Iterable[ToolStreamEvent]:
        self._buffer += text
        while True:
            if self._state == "gate":
                verdict = _gate_verdict(self._buffer)
                if verdict == "bare":
                    self._state = "bare"
                elif verdict == "streaming" or len(self._buffer) >= _GATE_CAP:
                    self._state = "text"
                    continue
                return
            if self._state == "bare":
                return
            if self._state == "text":
                found = self._find_open()
                if found is None:
                    hold = _longest_partial_token(self._buffer, _OPEN_TOKENS)
                    if len(self._buffer) > hold:
                        emit_len = len(self._buffer) - hold
                        fragment = self._buffer[:emit_len]
                        self._buffer = self._buffer[emit_len:]
                        yield ToolStreamEvent("content", fragment)
                    return
                start, token, family = found
                if start > 0:
                    yield ToolStreamEvent("content", self._buffer[:start])
                self._buffer = self._buffer[start + len(token):]
                self._family = family
                self._open_text = token
                self._state = "probe"
            elif self._state == "probe":
                if not (yield from self._probe()):
                    return
            elif self._state == "block":
                close = self._find_close(self._buffer)
                if close is None:
                    return
                end, close_token = close
                block = self._open_text + self._buffer[:end] + close_token
                self._buffer = self._buffer[end + len(close_token):]
                self._reset_call()
                yield from self._emit_block(block)
            elif self._state in ("raw_tail", "raw_sink"):
                close = self._find_close(self._buffer)
                if close is None:
                    self._buffer = self._buffer[-_MAX_CLOSE_HOLD:]
                    return
                end, close_token = close
                self._buffer = self._buffer[end + len(close_token):]
                yield self._done()
                self._reset_call()
            elif self._state == "raw":
                if not (yield from self._raw()):
                    return
            else:  # param
                if not (yield from self._param()):
                    return

    def _probe(self) -> Iterable[ToolStreamEvent]:
        """Pick the call's mode; nothing has been emitted for it yet, so
        every degrade to "block" is lossless."""
        if self._family.opens == ("<|tool_call_start|>", ):
            self._state = "block"
            return True
        if self._family.open_is_prefix:
            end = self._buffer.find(">")
            if end < 0:
                if len(self._buffer) > _PROBE_CAP:
                    self._state = "block"
                    return True
                return False
            if end == 0:
                # "<function=>" never matches the whole-text regex.
                yield ToolStreamEvent("content", self._open_text)
                self._reset_call()
                return True
            name = self._buffer[:end].strip()
            self._open_text += self._buffer[:end + 1]
            self._buffer = self._buffer[end + 1:]
            if _tool_name_allowed(name, self._config):
                self._start_param(name)
                yield self._head()
            else:
                self._state = "block"
            return True
        match = _RAW_HEAD_RE.match(self._buffer)
        if match:
            try:
                name = json.loads(f'"{match.group(1)}"')
            except ValueError:
                name = None
            if name and _tool_name_allowed(name, self._config):
                self._name = name
                args_start = match.end() - 1
                self._args_prefix = self._buffer[:args_start]
                self._buffer = self._buffer[args_start:]
                self._scanner = _JsonScanner()
                self._state = "raw"
            else:
                self._state = "block"
            return True
        if (self._find_close(self._buffer) is not None
                or len(self._buffer) > _PROBE_CAP):
            self._state = "block"
            return True
        return False

    def _raw(self) -> Iterable[ToolStreamEvent]:
        fragment = ""
        buffer = self._buffer
        for position, ch in enumerate(buffer):
            result = self._scanner.push(ch)
            if result == "error":
                if self._head_out:
                    logger.warning(
                        "streaming tool call %s: arguments stopped at a "
                        "strict-JSON violation; output may be truncated",
                        self._name)
                    self._buffer = buffer[position:]
                    self._state = "raw_sink"
                else:
                    # Lossless degrade: nothing emitted for this call yet.
                    self._buffer = (self._args_prefix + self._raw_consumed +
                                    buffer[position:])
                    self._state = "block"
                break
            self._raw_consumed += ch
            if self._head_out:
                fragment += ch
            else:
                self._pending += ch
                if self._scanner.confirmed:
                    yield self._head()
                    fragment = self._pending
                    self._pending = ""
            if result == "done":
                self._buffer = buffer[position + 1:]
                self._state = "raw_tail"
                break
        else:
            self._buffer = ""
        if fragment:
            yield self._args(fragment)
        return self._state != "raw"

    def _param(self) -> Iterable[ToolStreamEvent]:
        self._body += self._buffer
        self._buffer = ""
        close = self._find_close(self._body)
        limit = close[0] if close else len(self._body)
        fragment = ""
        for match in _PARAM_RE.finditer(self._body, self._body_pos, limit):
            self._body_pos = match.end()
            if self._poisoned:
                continue
            key = match.group(1).strip()
            self._acc[key] = _coerce_param(
                match.group(2).strip(), self._param_types.get(key))
            partial = _arguments_to_json(self._acc)[:-1]
            if not partial.startswith(self._sent):
                # A repeated key rewrote already-sent bytes; the diff is no
                # longer append-only, so arguments output must stop here.
                logger.warning(
                    "streaming tool call %s: non-monotonic parameter "
                    "update; arguments output stops here", self._name)
                self._poisoned = True
                continue
            fragment += partial[len(self._sent):]
            self._sent = partial
        if close is not None and not self._poisoned:
            fragment += _arguments_to_json(self._acc)[len(self._sent):]
        if fragment:
            yield self._args(fragment)
        if close is None:
            return False
        end, close_token = close
        yield self._done()
        self._buffer = self._body[end + len(close_token):]
        self._reset_call()
        return True

    def flush(self) -> Iterable[ToolStreamEvent]:
        if (self._state in ("raw", "raw_tail", "raw_sink", "param")
                and self._head_out):
            # The head already streamed and cannot be recalled.
            if self._state == "param" and not self._poisoned:
                tail = _arguments_to_json(self._acc)[len(self._sent):]
                if tail:
                    yield self._args(tail)
            yield self._done()
            withheld = ""
        elif self._state == "raw":
            # Truncated before anything streamed for this call: rejoin the
            # whole-text re-parse with every withheld byte.
            withheld = (self._open_text + self._args_prefix +
                        self._raw_consumed + self._buffer)
        elif self._state in ("probe", "block"):
            withheld = self._open_text + self._buffer
        else:
            withheld = self._buffer
        self._reset_call()
        self._buffer = ""
        if not withheld:
            return
        events, _ = self._whole.parse(withheld, self._config)
        for event in events:
            if event["type"] == "content":
                if event["text"]:
                    yield ToolStreamEvent("content", event["text"])
            else:
                yield from self._emit_call(event["tool_call"])

    def _head(self) -> ToolStreamEvent:
        self._head_out = True
        index = self._next_index
        self._next_index += 1
        return ToolStreamEvent("tool_head",
                               index=index,
                               call_id=_new_call_id(),
                               name=self._name)

    def _args(self, text: str) -> ToolStreamEvent:
        return ToolStreamEvent("tool_args", text, index=self._next_index - 1)

    def _done(self) -> ToolStreamEvent:
        return ToolStreamEvent("tool_done", index=self._next_index - 1)

    def _start_param(self, name: str) -> None:
        self._name = name
        self._param_types = _param_types_for(name, self._config)
        self._body = ""
        self._body_pos = 0
        self._acc = {}
        self._sent = ""
        self._poisoned = False
        self._state = "param"

    def _reset_call(self) -> None:
        self._state = "text"
        self._family = None
        self._open_text = ""
        self._name = ""
        self._head_out = False
        self._scanner = None
        self._args_prefix = ""
        self._raw_consumed = ""
        self._pending = ""

    def _find_open(self):
        best = None
        for family in _MARKER_FAMILIES:
            for token in family.opens:
                idx = self._buffer.find(token)
                if idx >= 0 and (best is None or idx < best[0] or
                                 (idx == best[0]
                                  and len(token) > len(best[1]))):
                    best = (idx, token, family)
        return best

    def _find_close(self, text: str):
        best = None
        for token in self._family.closes:
            idx = text.find(token)
            if idx >= 0 and (best is None or idx < best[0]):
                best = (idx, token)
        return best

    def _emit_block(self, block: str) -> Iterable[ToolStreamEvent]:
        calls = _parse_tool_block(block, self._config)
        if not calls:
            # Malformed: byte-identical with the whole-text malformed branch.
            yield ToolStreamEvent("content", block)
            return
        for call in calls:
            yield from self._emit_call(call)

    def _emit_call(self, call: ToolCall) -> Iterable[ToolStreamEvent]:
        index = self._next_index
        self._next_index += 1
        yield ToolStreamEvent("tool_head",
                              index=index,
                              call_id=call.id,
                              name=call.name)
        if call.arguments:
            yield ToolStreamEvent("tool_args", call.arguments, index=index)
        yield ToolStreamEvent("tool_done", index=index)


def _select_parser(model_dir: str, parser_name: str = "auto"):
    return _PARSERS.get(model_dir, parser_name)


def list_tool_parsers() -> List[str]:
    return _PARSERS.names()


def _parser_name_for_model(model_dir: str) -> str:
    model_type = ""
    try:
        with open(runtime_config_path(model_dir)) as f:
            config = json.load(f)
        # Gemma 4 runtime configs identify the family under "model".
        model_type = str(
            config.get("model_type") or config.get("model") or "").lower()
    except (OSError, ValueError, AttributeError):
        pass
    # The config's family wins over the directory name: Nemotron Bolt is a
    # Gemma 4 checkpoint that speaks the Gemma 4 tool grammar.
    if "gemma4" in model_type:
        return "gemma4"
    name = f"{model_type} {os.path.basename(model_dir).lower()}"
    if model_type == "lfm2" or (not model_type and "lfm2" in name):
        return "lfm2"
    if model_type in ("lfm3", "lfm3_vl") or (not model_type
                                             and "lfm3" in name):
        return "lfm3"
    if "qwen3" in name and "coder" in name:
        return "qwen3_xml"
    if "qwen" in name:
        return "hermes"
    if "nemotron" in name:
        return "nemotron"
    if "openai" in name or "gpt-oss" in name:
        return "openai"
    if "gemma4" in name or "gemma-4" in name:
        return "gemma4"
    return "generic"


def _parse_tool_block(block: str, tool_config: ToolConfig) -> List[ToolCall]:
    body = _strip_tool_tags(block)
    if block.strip().startswith("<|tool_call_start|>"):
        return _parse_pythonic_call_list(body, tool_config)
    calls = _parse_atem_calls(body, tool_config)
    if calls:
        return calls
    calls = _parse_qwen_xml_calls(body, tool_config)
    if calls:
        return calls
    payload = _loads_payload(body)
    if payload is None:
        calls = _parse_pythonic_calls(body, tool_config)
        return calls
    return list(_calls_from_payload(payload, tool_config))


def _strip_tool_tags(text: str) -> str:
    body = text.strip()
    for pattern in _STRIP_TAG_PATTERNS:
        match = pattern.match(body)
        if match:
            return match.group(1).strip()
    return _strip_code_fence(body)


def _strip_code_fence(text: str) -> str:
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text.strip(), flags=re.S)
    return match.group(1).strip() if match else text.strip()


def _loads_payload(text: str) -> Optional[Any]:
    body = _strip_code_fence(text)
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(body)
        except (ValueError, SyntaxError, TypeError):
            pass
    return None


def _calls_from_payload(payload: Any,
                        tool_config: ToolConfig) -> Iterable[ToolCall]:
    if isinstance(payload, dict) and isinstance(payload.get("tool_calls"),
                                                list):
        payload = payload["tool_calls"]
    if isinstance(payload, dict):
        call = _call_from_dict(payload, tool_config)
        if call:
            yield call
        return
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                call = _call_from_dict(item, tool_config)
                if call:
                    yield call


def _call_from_dict(data: Dict[str, Any],
                    tool_config: ToolConfig) -> Optional[ToolCall]:
    function = data.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        arguments = function.get("arguments", {})
    else:
        name = data.get("name")
        arguments = data.get("arguments", data.get("parameters", {}))
    if not isinstance(name, str) or not _tool_name_allowed(name, tool_config):
        return None
    return ToolCall(
        id=data.get("id")
        if isinstance(data.get("id"), str) else _new_call_id(),
        name=name,
        arguments=_arguments_to_json(arguments),
    )


def _param_types_for(name: str, tool_config: ToolConfig) -> Dict[str, str]:
    """Map each parameter name -> its JSON-schema ``type`` for the named function."""
    for tool in tool_config.callable_tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name") == name:
            props = (fn.get("parameters") or {}).get("properties")
            if isinstance(props, dict):
                return {
                    k: v.get("type")
                    for k, v in props.items()
                    if isinstance(v, dict) and isinstance(v.get("type"), str)
                }
    return {}


def _coerce_param(value: str, ptype: Optional[str]) -> Any:
    """Coerce an XML-extracted string to its declared JSON-schema type.

    Qwen's ``<parameter=...>...</parameter>`` values are always text; without
    this the arguments stay stringly-typed (``base="10"``) and fail strict
    consumers such as BFCL AST matching, which expects ``base=10``.
    """
    v = value.strip()
    try:
        if ptype == "integer":
            return int(v)
        if ptype == "number":
            f = float(v)
            return int(f) if f.is_integer() else f
        if ptype == "boolean":
            return v.lower() in ("true", "1", "yes")
        if ptype in ("array", "object"):
            return json.loads(v)
    except (ValueError, json.JSONDecodeError):
        return value
    return value


def _parse_qwen_xml_calls(text: str,
                          tool_config: ToolConfig) -> List[ToolCall]:
    calls = []
    for match in re.finditer(r"<function=([^>]+)>(.*?)</function>",
                             text,
                             flags=re.S):
        name = match.group(1).strip()
        if not _tool_name_allowed(name, tool_config):
            continue
        ptypes = _param_types_for(name, tool_config)
        args: Dict[str, Any] = {}
        for param in _PARAM_RE.finditer(match.group(2)):
            pname = param.group(1).strip()
            args[pname] = _coerce_param(
                param.group(2).strip(), ptypes.get(pname))
        calls.append(
            ToolCall(id=_new_call_id(),
                     name=name,
                     arguments=_arguments_to_json(args)))
    return calls


def _parse_atem_calls(text: str, tool_config: ToolConfig) -> List[ToolCall]:
    calls = []
    for match in _ATEM_INVOKE_RE.finditer(text):
        name = match.group(1)
        if not _tool_name_allowed(name, tool_config):
            continue
        parameter_types = _param_types_for(name, tool_config)
        arguments: Dict[str, Any] = {}
        for parameter in _ATEM_PARAM_RE.finditer(match.group(2)):
            parameter_name = parameter.group(1)
            value = parameter.group(2)
            arguments[parameter_name] = _coerce_param(
                value, parameter_types.get(parameter_name))
        calls.append(
            ToolCall(id=_new_call_id(),
                     name=name,
                     arguments=_arguments_to_json(arguments)))
    return calls


class _JsonLiterals(ast.NodeTransformer):
    """Accept JSON literals in nested provider-template argument values."""

    def visit_Name(self, node):
        values = {"true": True, "false": False, "null": None}
        return ast.Constant(values[node.id]) if node.id in values else node


def _parse_pythonic_call_list(text: str,
                              tool_config: ToolConfig) -> List[ToolCall]:
    """Parse LFM tool lists as literal data, never executable expressions."""
    try:
        expression = ast.parse(text, mode="eval").body
        if not isinstance(expression, ast.List):
            return []
        calls = []
        for item in expression.elts:
            if (not isinstance(item, ast.Call)
                    or not isinstance(item.func, ast.Name) or item.args
                    or not _tool_name_allowed(item.func.id, tool_config)):
                return []
            arguments = {}
            for keyword in item.keywords:
                if keyword.arg is None or keyword.arg in arguments:
                    return []
                arguments[keyword.arg] = ast.literal_eval(
                    _JsonLiterals().visit(keyword.value))
            calls.append(
                ToolCall(id=_new_call_id(),
                         name=item.func.id,
                         arguments=json.dumps(arguments,
                                              ensure_ascii=False,
                                              allow_nan=False)))
        return calls
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return []


def normalize_tool_history(messages: List[Dict[str, Any]],
                           model_dir: str) -> List[Dict[str, Any]]:
    """Decode OpenAI argument strings for templates requiring object values."""
    if (not any(
            message.get("tool_calls") or message.get("function_call")
            for message in messages)
            or _parser_name_for_model(model_dir) not in ("lfm2", "lfm3")):
        return messages
    normalized = copy.deepcopy(messages)
    for message in normalized:
        calls = message.get("tool_calls") or []
        if not calls and message.get("function_call"):
            calls = [{"function": message["function_call"]}]
        for call in calls:
            function = call.get("function", call)
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments) if arguments else {}
            if not isinstance(arguments, dict):
                raise ValueError(
                    "The model's chat template requires object-valued tool-call arguments"
                )
            function["arguments"] = arguments
    return normalized


def _parse_pythonic_calls(text: str,
                          tool_config: ToolConfig) -> List[ToolCall]:
    calls = []
    for line in text.strip().splitlines():
        match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\((.*)\)\s*,?\s*$", line)
        if not match:
            continue
        name = match.group(1)
        if not _tool_name_allowed(name, tool_config):
            continue
        calls.append(
            ToolCall(id=_new_call_id(),
                     name=name,
                     arguments=_arguments_to_json(
                         _parse_python_args(match.group(2)))))
    return calls


def _parse_python_args(args_src: str) -> Dict[str, Any]:
    try:
        expr = ast.parse(f"f({args_src})", mode="eval").body
    except SyntaxError:
        return {"__raw__": args_src}
    if not isinstance(expr, ast.Call):
        return {"__raw__": args_src}
    args: Dict[str, Any] = {}
    for kw in expr.keywords:
        if kw.arg is not None:
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except ValueError:
                args[kw.arg] = ast.unparse(kw.value)
    return args


def _tool_name_allowed(name: str, tool_config: ToolConfig) -> bool:
    if tool_config.forced_name and name != tool_config.forced_name:
        return False
    names = tool_config.names
    return not names or name in names


def _arguments_to_json(arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            json.loads(arguments)
            return arguments
        except ValueError:
            return json.dumps({"__raw__": arguments}, ensure_ascii=False)
    return json.dumps(arguments or {}, ensure_ascii=False)


def _new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"
