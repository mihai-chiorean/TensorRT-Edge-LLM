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

import json

import pytest

from tensorrt_edgellm.server.parsing import tool_calling
from tensorrt_edgellm.server.parsing.tool_calling import (
    ParsedAssistantOutput, parse_assistant_output, stream_assistant_output,
    validate_tool_request)


def _tools():
    return [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string"
                    }
                },
            },
        },
    }]


def _config(tool_choice="auto", parallel=True):
    return validate_tool_request(
        [{
            "role": "user",
            "content": "Weather?"
        }],
        _tools(),
        tool_choice,
        parallel,
    )


def test_validates_tool_request():
    messages = [{
        "role":
        "assistant",
        "content":
        None,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city":"Paris"}',
            },
        }],
    }, {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": {
            "temperature": 22
        },
    }]
    config = validate_tool_request(messages, _tools(), "required", False)
    assert config.tool_choice == "required"
    assert not config.parallel_tool_calls

    with pytest.raises(ValueError, match="Unknown forced tool name"):
        validate_tool_request(messages, _tools(), {
            "type": "function",
            "function": {
                "name": "missing"
            },
        })
    with pytest.raises(ValueError, match="Dangling tool_call_id"):
        validate_tool_request([{
            "role": "tool",
            "tool_call_id": "missing",
            "content": "42",
        }])


def test_parses_reasoning_and_multiple_tool_calls(tmp_path):
    text = (
        "<think>plan</think>Before"
        "<function=get_weather><parameter=city>Paris</parameter></function>"
        '<tool_call>{"name":"get_weather","arguments":{"city":"Tokyo"}}'
        "</tool_call>After")
    parsed = parse_assistant_output(text,
                                    _config(),
                                    str(tmp_path),
                                    reasoning_parser="qwen3")
    assert parsed.reasoning == "plan"
    assert parsed.content == "BeforeAfter"
    assert [json.loads(call.arguments)["city"]
            for call in parsed.tool_calls] == ["Paris", "Tokyo"]


def test_normal_output_is_content_without_reasoning_parser(tmp_path):
    parsed = parse_assistant_output("ordinary answer", _config("none"),
                                    str(tmp_path))
    assert parsed.content == "ordinary answer"
    assert parsed.reasoning == ""


def test_filters_forced_tool(tmp_path):
    text = '<tool_call>{"name":"other","arguments":{}}</tool_call>'
    parsed = parse_assistant_output(
        text,
        _config({
            "type": "function",
            "function": {
                "name": "get_weather"
            },
        }),
        str(tmp_path),
    )
    assert parsed.tool_calls == []
    assert parsed.content == text


@pytest.mark.parametrize("reasoning,implicit", [
    ("<think>plan</think>", None),
    ("plan</think>", True),
    ("", None),
])
def test_streams_content_reasoning_and_tools_across_chunk_boundaries(
        tmp_path, reasoning, implicit):
    """Reasoning splits with or without its opening tag when enabled; by
    default, untagged output with tools stays content."""
    parser = stream_assistant_output(_config(),
                                     str(tmp_path),
                                     reasoning_parser="qwen3",
                                     allow_implicit_reasoning=implicit)
    events = []
    for chunk in (
            reasoning[:3],
            reasoning[3:-1],
            reasoning[-1:] + "Before<tool_",
            'call>{"name":"get_weather","arguments":{"city":',
            '"Paris"}}</tool_call>After',
    ):
        events.extend(parser.feed(chunk))
    events.extend(parser.flush())

    assert "".join(
        event["text"] for event in events
        if event["type"] == "reasoning") == ("plan" if reasoning else "")
    assert "".join(event["text"] for event in events
                   if event["type"] == "content") == "BeforeAfter"
    calls = [
        event["tool_call"] for event in events if event["type"] == "tool_call"
    ]
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert json.loads(calls[0].arguments) == {"city": "Paris"}


def test_stream_parser_flushes_untagged_provider_format(tmp_path):
    parser = stream_assistant_output(_config(), str(tmp_path))
    events = list(parser.feed('get_weather(city="Paris")'))
    events.extend(parser.flush())

    assert len(events) == 1
    assert events[0]["type"] == "tool_call"
    assert json.loads(events[0]["tool_call"].arguments) == {"city": "Paris"}


def test_parses_muse_glimmer_atem_tool_call(tmp_path):
    text = ("<atem:function_calls>\n"
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls>")
    parsed = parse_assistant_output(text, _config(), str(tmp_path))
    assert parsed.content == ""
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "get_weather"
    assert json.loads(parsed.tool_calls[0].arguments) == {"city": "Paris"}


def test_streams_muse_glimmer_atem_tool_call(tmp_path):
    parser = stream_assistant_output(_config(), str(tmp_path))
    events = []
    for chunk in (
            "<atem:function_",
            'calls>\n<atem:invoke name="get_weather">\n',
            '<atem:parameter name="city">Par',
            "is</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
    ):
        events.extend(parser.feed(chunk))
    events.extend(parser.flush())
    calls = [
        event["tool_call"] for event in events if event["type"] == "tool_call"
    ]
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert json.loads(calls[0].arguments) == {"city": "Paris"}


def test_lfm2_pythonic_tool_calls(tmp_path):
    """LFM call lists preserve function order and convert literals to JSON."""
    text = (
        '<|tool_call_start|>[get_weather(city="Paris", '
        'options=[true, null]), get_weather(city="Tokyo")]<|tool_call_end|>')
    parsed = parse_assistant_output(text, _config(), str(tmp_path))
    assert parsed.content == ""
    assert [(call.name, json.loads(call.arguments))
            for call in parsed.tool_calls] == [
                ("get_weather", {
                    "city": "Paris",
                    "options": [True, None]
                }),
                ("get_weather", {
                    "city": "Tokyo"
                }),
            ]


@pytest.mark.parametrize("body", [
    '[get_weather(city="Paris")',
    '[unknown(city="Paris")]',
    '[get_weather(city=run_command())]',
])
def test_lfm2_invalid_calls_remain_text(tmp_path, body):
    """Incomplete, unknown, or executable calls remain ordinary text."""
    text = f"<|tool_call_start|>{body}<|tool_call_end|>"
    parsed = parse_assistant_output(text, _config(), str(tmp_path))
    assert parsed.malformed and not parsed.tool_calls
    assert parsed.content == text


def test_lfm2_history_uses_object_arguments_without_mutating_openai_history(
        tmp_path):
    """Provider replay decodes JSON arguments while preserving the caller's history."""
    from tensorrt_edgellm.server.parsing import tool_calling

    (tmp_path / "config.json").write_text('{"model_type":"lfm2"}')
    function = {"name": "get_weather", "arguments": '{"city":"Paris"}'}
    history = [{
        "role":
        "assistant",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": function
        }]
    }]
    normalized = tool_calling.normalize_tool_history(history, str(tmp_path))
    assert normalized[0]["tool_calls"][0]["function"]["arguments"] == {
        "city": "Paris"
    }
    assert function["arguments"] == '{"city":"Paris"}'
    (tmp_path / "config.json").write_text('{"model_type":"qwen3"}')
    assert tool_calling.normalize_tool_history(history,
                                               str(tmp_path)) == history


def test_lfm2_reasoning_detection_preserves_nonreasoning_templates(tmp_path):
    """Only LFM templates opening reasoning split implicit reasoning from answers."""
    from tensorrt_edgellm.server.parsing import reasoning

    (tmp_path / "config.json").write_text('{"model_type":"lfm2"}')
    path = tmp_path / "tokenizer_config.json"
    path.write_text(
        json.dumps(
            {"chat_template": '{{ "<|im_start|>assistant\\n<think>" }}'}))
    parser = reasoning.REASONING_PARSERS.resolve("auto", str(tmp_path))
    assert parser.always_enabled
    assert parser.extract("Work.</think>42") == ("Work.", "42")
    (tmp_path /
     "chat_template.jinja").write_text('{{ "<|im_start|>assistant\\n" }}')
    assert reasoning.REASONING_PARSERS.resolve("auto", str(tmp_path)) is None

    (tmp_path / "config.json").write_text('{"model_type":"qwen3"}')
    parser = reasoning.REASONING_PARSERS.resolve("auto", str(tmp_path))
    assert parser is not None and not parser.always_enabled


@pytest.mark.parametrize("stream", [False, True])
def test_lfm3_auto_reasoning_and_xml_tools(tmp_path, stream):
    """LFM3 auto parsing separates reasoning and XML tools across chunk boundaries."""
    (tmp_path / "config.json").write_text('{"model_type":"lfm3"}')
    text = ("<think>plan</think>Before<tool_call>\n"
            "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
            "</function>\n</tool_call>After")
    if stream:
        parser = stream_assistant_output(_config(),
                                         str(tmp_path),
                                         reasoning_parser="auto")
        events = []
        for character in text:
            events.extend(parser.feed(character))
        events.extend(parser.flush())
        parsed = ParsedAssistantOutput(events)
    else:
        parsed = parse_assistant_output(text,
                                        _config(),
                                        str(tmp_path),
                                        reasoning_parser="auto")
    assert (parsed.reasoning, parsed.content) == ("plan", "BeforeAfter")
    assert [(call.name, json.loads(call.arguments))
            for call in parsed.tool_calls] == [("get_weather", {
                "city": "Paris"
            })]


# ---------------------------------------------------------------------------
# Gemma 4 native tool protocol
# ---------------------------------------------------------------------------


def _gemma_config(tmp_path, tool_choice="auto"):
    (tmp_path / "config.json").write_text(json.dumps({"model": "gemma4_text"}))
    tools = [{
        "type": "function",
        "function": {
            "name": "set_volume",
            "parameters": {
                "type": "object",
                "properties": {
                    "percent": {
                        "type": "integer"
                    },
                },
            },
        },
    }]
    return validate_tool_request([{
        "role": "user",
        "content": "Set volume"
    }], tools, tool_choice)


def _gemma_stream(config, model_dir, strip_tokens=()):
    return tool_calling._select_parser(str(model_dir), "auto").stream_events(
        config, strip_tokens)


def _feed_all(parser, deltas):
    """Return per-delta event lists plus the finish events."""
    out = [parser.feed(d) for d in deltas]
    out.append(parser.finish())
    return out


def _texts(events):
    return [e["text"] for e in events if e["type"] == "content"]


def test_gemma4_parser_is_selected_from_runtime_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model": "gemma4_text"}))
    assert tool_calling._parser_name_for_model(str(tmp_path)) == "gemma4"
    assert "gemma4" in tool_calling.list_tool_parsers()


def test_parses_gemma4_tool_calls(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model": "gemma4_text"}))
    tools = [{
        "type": "function",
        "function": {
            "name": "set_volume",
            "parameters": {
                "type": "object",
                "properties": {
                    "percent": {
                        "type": "integer"
                    },
                    "mode": {
                        "type": "string"
                    },
                },
            },
        },
    }]
    config = validate_tool_request([{
        "role": "user",
        "content": "Set volume"
    }], tools, "required")

    parsed = parse_assistant_output('call:set_volume{mode:louder,percent:75}',
                                    config, str(tmp_path))
    assert parsed.content == ""
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "set_volume"
    assert json.loads(parsed.tool_calls[0].arguments) == {
        "mode": "louder",
        "percent": 75,
    }

    tagged = parse_assistant_output(
        '<|tool_call>call:set_volume{mode:<|"|>a,b<|"|>,percent:40}'
        '<tool_call|>', config, str(tmp_path))
    assert json.loads(tagged.tool_calls[0].arguments) == {
        "mode": "a,b",
        "percent": 40,
    }

    premature = parse_assistant_output(
        "call:set_volume{percent:75,mode:louder}"
        "I have already changed the volume.", config, str(tmp_path))
    assert premature.content == ""
    assert len(premature.tool_calls) == 1
    assert json.loads(premature.tool_calls[0].arguments) == {
        "mode": "louder",
        "percent": 75,
    }


def test_rejects_malformed_gemma4_tool_call(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model": "gemma4_text"}))
    with pytest.raises(tool_calling.ToolProtocolError):
        parse_assistant_output("call:get_weather{city:Paris,city:London}",
                               _config(), str(tmp_path))


def test_gemma4_stream_parser_releases_prose_incrementally(tmp_path):
    config = _gemma_config(tmp_path)
    parser = _gemma_stream(config, tmp_path, strip_tokens=("<|im_end|>", ))

    per_delta = _feed_all(parser, ["Owls ", "can ", "rotate<", "|to", "wn"])
    assert _texts(per_delta[0]) == ["Owls "]
    assert _texts(per_delta[1]) == ["can "]
    # "<" and "<|to" may still open a tool-call block: held back.
    assert _texts(per_delta[2]) == ["rotate"]
    assert per_delta[3] == []
    assert _texts(per_delta[4]) == ["<|town"]
    assert per_delta[5] == []


def test_gemma4_stream_parser_block_after_prose(tmp_path):
    config = _gemma_config(tmp_path)
    parser = _gemma_stream(config, tmp_path)

    per_delta = _feed_all(parser, [
        "Sure. <|tool_call>call:set_vol",
        "ume{percent:40}<tool_ca",
        "ll|> Done.",
    ])
    assert _texts(per_delta[0]) == ["Sure. "]
    assert per_delta[1] == []
    assert [e["type"] for e in per_delta[2]] == ["tool_call"]
    call = per_delta[2][0]["tool_call"]
    assert call.name == "set_volume"
    assert json.loads(call.arguments) == {"percent": 40}
    assert per_delta[3] == []


def test_gemma4_stream_parser_ignores_a_closer_inside_a_string_argument(
        tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model": "gemma4_text"}))
    tools = [{
        "type": "function",
        "function": {
            "name": "say",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string"
                    },
                },
            },
        },
    }]
    config = validate_tool_request([{
        "role": "user",
        "content": "Say it"
    }], tools, "auto")
    parser = _gemma_stream(config, tmp_path)

    per_delta = _feed_all(parser, [
        '<|tool_call>call:say{text:<|"|>a <tool_call|> b<|"|>}',
        "<tool_call|>",
    ])
    assert per_delta[0] == []
    assert [e["type"] for e in per_delta[1]] == ["tool_call"]
    assert json.loads(per_delta[1][0]["tool_call"].arguments) == {
        "text": "a <tool_call|> b"
    }


def test_gemma4_stream_parser_bare_call_holds_and_drops_trailing_prose(
        tmp_path):
    config = _gemma_config(tmp_path, "required")
    parser = _gemma_stream(config, tmp_path)

    per_delta = _feed_all(
        parser,
        ["ca", "ll:set_volume{per", "cent:75}", "I have changed the volume."])
    assert per_delta[:4] == [[], [], [], []]
    assert [e["type"] for e in per_delta[4]] == ["tool_call"]
    assert json.loads(per_delta[4][0]["tool_call"].arguments) == {
        "percent": 75
    }


def test_gemma4_stream_parser_start_holdback_only_for_call_prefix(tmp_path):
    config = _gemma_config(tmp_path)
    parser = _gemma_stream(config, tmp_path)
    per_delta = _feed_all(parser, ["  ", "ca", "ts fly"])
    assert per_delta[0] == [] and per_delta[1] == []
    assert _texts(per_delta[2]) == ["  cats fly"]

    parser = _gemma_stream(config, tmp_path)
    assert _texts(parser.feed("Owls")) == ["Owls"]

    parser = _gemma_stream(config, tmp_path)
    assert parser.feed("ca") == []
    assert _texts(parser.finish()) == ["ca"]


def test_gemma4_stream_parser_malformed_block_fails_closed(tmp_path):
    config = _gemma_config(tmp_path)
    parser = _gemma_stream(config, tmp_path)
    block = "<|tool_call>call:set_volume{percent:1,percent:2}<tool_call|>"
    assert _texts(parser.feed("Hi ")) == ["Hi "]
    with pytest.raises(tool_calling.ToolProtocolError):
        parser.feed(block)
    with pytest.raises(tool_calling.ToolProtocolError):
        parser.feed("Success!")
    with pytest.raises(tool_calling.ToolProtocolError):
        parser.finish()


def test_gemma4_stream_parser_unterminated_block_fails_closed(tmp_path):
    config = _gemma_config(tmp_path)
    parser = _gemma_stream(config, tmp_path)
    assert _texts(parser.feed("Hi <|tool_call>call:set_volume{")) == ["Hi "]
    with pytest.raises(tool_calling.ToolProtocolError) as raised:
        parser.finish()
    assert raised.value.reason == "incomplete"


def test_gemma4_stream_parser_strips_tokens(tmp_path):
    config = _gemma_config(tmp_path)
    parser = _gemma_stream(config, tmp_path, strip_tokens=("<|im_end|>", ))
    per_delta = _feed_all(parser, ["Bye<|im_", "end|>", "<|im_end|>"])
    assert _texts(per_delta[0]) == ["Bye"]
    assert per_delta[1] == [] and per_delta[2] == [] and per_delta[3] == []

    parser = _gemma_stream(config, tmp_path, strip_tokens=("<|im_end|>", ))
    per_delta = _feed_all(parser, ["call:set_volume{percent:5}<|im_end|>"])
    assert [e["type"] for e in per_delta[1]] == ["tool_call"]


def test_gemma4_stream_parser_matches_whole_output_parser(tmp_path):
    """Chunking must not change the event sequence the whole-output parser
    produces, for every split point of representative outputs."""
    config = _gemma_config(tmp_path)
    samples = [
        "Owls can rotate their heads. <|tool_call>call:set_volume{percent:40}"
        "<tool_call|> Done.",
        "call:set_volume{percent:75}I have changed the volume.",
        "  call:set_volume{percent:75}",
        "Plain <| prose with < angle brackets<|im_end|>",
        "<|tool_call>call:set_volume{percent:3}<tool_call|>"
        "<|tool_call>call:set_volume{percent:4}<tool_call|>",
    ]
    for sample in samples:
        expected = parse_assistant_output(sample.replace("<|im_end|>", ""),
                                          config, str(tmp_path))
        for split in range(len(sample) + 1):
            parser = _gemma_stream(config,
                                   tmp_path,
                                   strip_tokens=("<|im_end|>", ))
            events = parser.feed(sample[:split]) + parser.feed(
                sample[split:]) + parser.finish()
            content = "".join(_texts(events))
            calls = [(e["tool_call"].name, e["tool_call"].arguments)
                     for e in events if e["type"] == "tool_call"]
            assert content == expected.content, (sample, split)
            assert calls == [(c.name, c.arguments)
                             for c in expected.tool_calls], (sample, split)


def test_gemma4_openai_stream_events_match_generic_shape(tmp_path):
    config = _gemma_config(tmp_path)
    parser = tool_calling._select_parser(str(tmp_path),
                                         "gemma4").stream(config)
    events = list(parser.feed("Sure. <|tool_call>call:set_volume{percent:40}"))
    events += list(parser.feed("<tool_call|>"))
    events += list(parser.flush())
    assert [e.kind for e in events
            ] == ["content", "tool_head", "tool_args", "tool_done"]
    assert events[0].text == "Sure. "
    assert events[1].name == "set_volume" and events[1].index == 0
    assert json.loads(events[2].text) == {"percent": 40}


_INVALID_GEMMA_TURNS = [
    "call:get_weather{city:Berkeley, California}",
    "call:get_weather{city:Berkeley, California}It is sunny.",
    'call:get_weather{city:"Berkeley, California}',
    'call:get_weather{city:<|"|>Berkeley, California}',
    'call:get_weather{city:<|"|>Paris<|"|>,city:<|"|>London<|"|>}',
    'call:get_weather{"city":"Paris","city":"London"}',
    'call:unknown{city:"Paris"}',
    "call:",
    "call:!not_a_name{}Success.",
    "call:get_weather{",
    "<|tool_call>",
    "<|tool_call>call:get_weather{city:Paris}",
    "<|tool_call>nonsense<tool_call|>Success.",
    "<|tool_call>call:unknown{}<tool_call|>Success.",
    "<|tool_call>call:get_weather{city:Paris,city:London}<tool_call|>Success.",
    "call:nothing here <|tool_call>call:get_weather{city:Paris}<tool_call|>",
    "<|tool_call>call:get_weather{city:Paris,city:London}<tool_call|>"
    "<|tool_call>call:get_weather{city:Paris}<tool_call|>",
]


@pytest.mark.parametrize("sample", _INVALID_GEMMA_TURNS)
def test_gemma4_protocol_failures_never_become_content(tmp_path, sample):
    _gemma_config(tmp_path)
    config = _config()
    with pytest.raises(tool_calling.ToolProtocolError):
        parse_assistant_output(sample, config, str(tmp_path))

    chunks = [[sample[:split], sample[split:]]
              for split in range(len(sample) + 1)] + [list(sample)]
    for pieces in chunks:
        parser = _gemma_stream(config, tmp_path)
        events = []
        with pytest.raises(tool_calling.ToolProtocolError) as raised:
            for piece in pieces:
                events.extend(parser.feed(piece))
            events.extend(parser.finish())
        assert events == [], pieces
        assert sample not in str(raised.value)
        with pytest.raises(tool_calling.ToolProtocolError):
            parser.feed("The operation succeeded.")
        with pytest.raises(tool_calling.ToolProtocolError):
            parser.finish()


@pytest.mark.parametrize("arguments, expected", [
    ('{city:<|"|>Berkeley, California<|"|>}', {
        "city": "Berkeley, California"
    }),
    ('{city:"Berkeley, California"}', {
        "city": "Berkeley, California"
    }),
    ('{"city":"Berkeley, California"}', {
        "city": "Berkeley, California"
    }),
    ('{city:"A } comma, quote \\" and slash \\\\"}', {
        "city": 'A } comma, quote " and slash \\'
    }),
    ('{city:<|"|>A } comma, quote " and colon :<|"|>}', {
        "city": 'A } comma, quote " and colon :'
    }),
    ('{nested:{items:[1,true,null,{label:"a,b"}]}}', {
        "nested": {
            "items": [1, True, None, {
                "label": "a,b"
            }]
        }
    }),
])
@pytest.mark.parametrize("tagged", [False, True])
def test_gemma4_quoted_arguments_every_split(tmp_path, arguments, expected,
                                             tagged):
    _gemma_config(tmp_path)
    config = _config()
    sample = "call:get_weather" + arguments
    if tagged:
        sample = "<|tool_call>" + sample + "<tool_call|>"
    sample += "I already did it."
    parsed = parse_assistant_output(sample, config, str(tmp_path))
    assert parsed.content == ""
    assert json.loads(parsed.tool_calls[0].arguments) == expected
    chunks = [[sample[:split], sample[split:]]
              for split in range(len(sample) + 1)] + [list(sample)]
    for pieces in chunks:
        parser = _gemma_stream(config, tmp_path)
        events = sum(_feed_all(parser, pieces), [])
        assert [e["type"] for e in events] == ["tool_call"]
        assert json.loads(events[0]["tool_call"].arguments) == expected


def test_gemma4_forced_tool_rejects_other_declared_name(tmp_path):
    config = _gemma_config(tmp_path, {
        "type": "function",
        "function": {
            "name": "set_volume"
        }
    })
    config.tools.extend(_tools())
    with pytest.raises(tool_calling.ToolProtocolError) as raised:
        parse_assistant_output("call:get_weather{city:Paris}", config,
                               str(tmp_path))
    assert raised.value.reason == "unauthorized"


def test_gemma4_illustrative_mid_prose_call_is_not_protocol(tmp_path):
    config = _gemma_config(tmp_path)
    sample = "For example, call:set_volume{percent:40} is tool syntax."
    assert parse_assistant_output(sample, config,
                                  str(tmp_path)).content == sample
    for split in range(len(sample) + 1):
        parser = _gemma_stream(config, tmp_path)
        events = sum(_feed_all(parser, [sample[:split], sample[split:]]), [])
        assert "".join(_texts(events)) == sample


def test_gemma4_leading_stripped_token_preserves_protocol_classification(
        tmp_path):
    config = _gemma_config(tmp_path)
    sample = " <|im_end|> call:unknown{}Success."
    for split in range(len(sample) + 1):
        parser = _gemma_stream(config, tmp_path, strip_tokens=("<|im_end|>", ))
        events = []
        with pytest.raises(tool_calling.ToolProtocolError):
            events.extend(parser.feed(sample[:split]))
            events.extend(parser.feed(sample[split:]))
            events.extend(parser.finish())
        assert events == []


# ---------------------------------------------------------------------------
# Required / forced tool choice stated in the system turn
# ---------------------------------------------------------------------------


def test_forced_tool_instruction_is_prepended_as_system_turn():
    messages = [{"role": "user", "content": "do it"}]
    injected = tool_calling.inject_tool_requirement(
        messages,
        _config({
            "type": "function",
            "function": {
                "name": "get_weather"
            }
        }))
    assert injected[0]["role"] == "system"
    assert "get_weather exactly once" in injected[0]["content"]
    assert injected[1:] == messages
    assert messages == [{"role": "user", "content": "do it"}]


def test_required_tool_instruction_extends_existing_system_turn():
    injected = tool_calling.inject_tool_requirement(
        [{
            "role": "system",
            "content": "trusted boundary"
        }, {
            "role": "user",
            "content": "do it"
        }], _config("required", parallel=False))
    assert injected[0]["role"] == "system"
    assert injected[0]["content"].startswith("trusted boundary\n\n")
    assert "must call exactly one of the declared tools" in (
        injected[0]["content"])
    assert injected[1] == {"role": "user", "content": "do it"}


def test_required_tool_instruction_allows_parallel_calls():
    injected = tool_calling.inject_tool_requirement([{
        "role": "user",
        "content": "do it"
    }], _config("required", parallel=True))
    assert "must call at least one of the declared tools" in (
        injected[0]["content"])


def test_tool_instruction_extends_system_content_blocks():
    system = {
        "role": "system",
        "content": [{
            "type": "text",
            "text": "trusted boundary"
        }]
    }
    injected = tool_calling.inject_tool_requirement(
        [system, {
            "role": "user",
            "content": "do it"
        }], _config("required"))
    assert len(injected) == 2
    assert injected[0]["content"][0] == {
        "type": "text",
        "text": "trusted boundary"
    }
    assert "must call" in injected[0]["content"][1]["text"]
    assert len(system["content"]) == 1


def test_auto_tool_choice_leaves_messages_alone():
    messages = [{"role": "user", "content": "do it"}]
    assert tool_calling.inject_tool_requirement(messages,
                                                _config("auto")) is messages
    assert tool_calling.inject_tool_requirement(messages,
                                                _config("none")) is messages


def test_generation_request_states_the_forced_tool():
    from tensorrt_edgellm.server.runtime.engine import LLM, SamplingParams

    class Rendered(Exception):
        pass

    def prepare(messages):
        raise Rendered(messages)

    llm = LLM.__new__(LLM)
    llm._prepare_messages_for_runtime = prepare
    with pytest.raises(Rendered) as rendered:
        llm._make_generation_request([{
            "role": "user",
            "content": "Weather?"
        }],
                                     SamplingParams(),
                                     tools=_tools(),
                                     tool_choice={
                                         "type": "function",
                                         "function": {
                                             "name": "get_weather"
                                         }
                                     })
    messages = rendered.value.args[0]
    assert messages[0]["role"] == "system"
    assert "get_weather exactly once" in messages[0]["content"]


@pytest.mark.parametrize("name", ["get-weather", "2fa_code"])
def test_gemma4_accepts_api_tool_name_alphabet(tmp_path, name):
    (tmp_path / "config.json").write_text(json.dumps({"model": "gemma4_text"}))
    config = validate_tool_request([{
        "role": "user",
        "content": "Go"
    }], [{
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": {}
            },
        },
    }], "auto")
    for text in (f"call:{name}{{}}",
                 f"<|tool_call>call:{name}{{}}<tool_call|>"):
        parsed = parse_assistant_output(text, config, str(tmp_path))
        assert [call.name for call in parsed.tool_calls] == [name]
        events = _feed_all(_gemma_stream(config, tmp_path), [text])
        assert [e["type"] for delta in events for e in delta] == ["tool_call"]


@pytest.mark.parametrize("value", ["1e999", "-1e999", "NaN", "Infinity"])
def test_gemma4_rejects_non_finite_numbers(tmp_path, value):
    config = _gemma_config(tmp_path)
    with pytest.raises(tool_calling.ToolProtocolError):
        parse_assistant_output(f"call:set_volume{{percent:{value}}}", config,
                               str(tmp_path))


# ---------------------------------------------------------------------------
# known_tools: callable but not rendered
# ---------------------------------------------------------------------------


def _function_tool(name, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "properties": properties
            },
        },
    }


def _volume_tool():
    return _function_tool(
        "set_volume", {
            "percent": {
                "type": "integer"
            },
            "mode": {
                "type": "string",
                "enum": ["quiet", "loud"]
            },
        })


def _lights_tool():
    return _function_tool("set_lights", {"on": {"type": "boolean"}})


def _gemma_known_config(tmp_path, tools=(), known=(), tool_choice=None):
    (tmp_path / "config.json").write_text(json.dumps({"model": "gemma4_text"}))
    return validate_tool_request([{
        "role": "user",
        "content": "Go"
    }],
                                 list(tools),
                                 tool_choice,
                                 known_tools=list(known))


def _stream_calls(config, model_dir, pieces):
    events = []
    parser = _gemma_stream(config, model_dir)
    for piece in pieces:
        events.extend(parser.feed(piece))
    events.extend(parser.finish())
    return [(e["tool_call"].name, json.loads(e["tool_call"].arguments))
            for e in events if e["type"] == "tool_call"]


def test_known_tool_call_is_parsed_and_typed_like_a_declared_one(tmp_path):
    known = _gemma_known_config(tmp_path,
                                tools=[_lights_tool()],
                                known=[_volume_tool()])
    declared = _gemma_known_config(tmp_path,
                                   tools=[_lights_tool(),
                                          _volume_tool()])
    text = "<|tool_call>call:set_volume{mode:loud,percent:75}<tool_call|>"
    expected = [("set_volume", {"mode": "loud", "percent": 75})]
    for config in (known, declared):
        parsed = parse_assistant_output(text, config, str(tmp_path))
        assert [(c.name, json.loads(c.arguments))
                for c in parsed.tool_calls] == expected
        assert _stream_calls(config, tmp_path, list(text)) == expected
        # Unquoted bare words are accepted only for string-typed parameters,
        # so typing must come from the known tool's schema.
        with pytest.raises(tool_calling.ToolProtocolError) as raised:
            parse_assistant_output("call:set_volume{percent:loud}", config,
                                   str(tmp_path))
        assert raised.value.reason == "malformed"


def test_known_only_request_parses_output_and_renders_nothing(tmp_path):
    config = _gemma_known_config(tmp_path, known=[_volume_tool()])
    assert config.tools == []
    assert config.tool_choice == "auto"
    assert config.parse_output
    assert config.render_tool_choice == "none"
    parsed = parse_assistant_output("call:set_volume{percent:5}", config,
                                    str(tmp_path))
    assert [c.name for c in parsed.tool_calls] == ["set_volume"]


@pytest.mark.parametrize("text", [
    "call:unknown{}",
    "<|tool_call>call:unknown{percent:5}<tool_call|>",
])
def test_tool_in_neither_list_is_unauthorized(tmp_path, text):
    config = _gemma_known_config(tmp_path,
                                 tools=[_lights_tool()],
                                 known=[_volume_tool()])
    with pytest.raises(tool_calling.ToolProtocolError) as raised:
        parse_assistant_output(text, config, str(tmp_path))
    assert raised.value.reason == "unauthorized"
    with pytest.raises(tool_calling.ToolProtocolError) as streamed:
        _stream_calls(config, tmp_path, list(text))
    assert streamed.value.reason == "unauthorized"


def test_tool_choice_none_disables_known_tool_parsing(tmp_path):
    config = _gemma_known_config(tmp_path,
                                 known=[_volume_tool()],
                                 tool_choice="none")
    assert not config.parse_output
    parsed = parse_assistant_output("call:set_volume{percent:5}", config,
                                    str(tmp_path))
    assert parsed.tool_calls == []


def test_known_tool_can_be_forced_and_required(tmp_path):
    forced = _gemma_known_config(tmp_path,
                                 tools=[_lights_tool()],
                                 known=[_volume_tool()],
                                 tool_choice={
                                     "type": "function",
                                     "function": {
                                         "name": "set_volume"
                                     }
                                 })
    assert forced.forced_name == "set_volume"
    with pytest.raises(tool_calling.ToolProtocolError):
        parse_assistant_output("call:set_lights{on:true}", forced,
                               str(tmp_path))
    required = _gemma_known_config(tmp_path,
                                   known=[_volume_tool()],
                                   tool_choice="required")
    assert required.render_tool_choice == "required"
    with pytest.raises(ValueError, match="requires at least one tool"):
        _gemma_known_config(tmp_path, tool_choice="required")


def test_name_in_both_lists_is_rejected_on_known_tools():
    with pytest.raises(
            tool_calling.ToolRequestError,
            match="both 'tools' and 'known_tools': set_volume") as raised:
        validate_tool_request([], [_volume_tool()],
                              known_tools=[_volume_tool()])
    assert raised.value.param == "known_tools"


@pytest.mark.parametrize(("entry", "message"), [
    ("x", r"known_tools\[1\] must be an object"),
    ({
        "type": "retrieval"
    }, r"known_tools\[1\].type must be 'function'"),
    ({
        "type": "function",
        "function": {
            "name": ""
        }
    }, r"known_tools\[1\].function.name must be a string"),
    ({
        "type": "function",
        "function": {
            "name": "other",
            "parameters": []
        }
    }, r"known_tools\[1\].function.parameters must be an object"),
    (_volume_tool(), "Duplicate tool name: set_volume"),
])
def test_invalid_known_tools_get_the_tools_validation_errors(entry, message):
    with pytest.raises(tool_calling.ToolRequestError, match=message) as raised:
        validate_tool_request([], None, known_tools=[_volume_tool(), entry])
    assert raised.value.param == "known_tools"
    with pytest.raises(tool_calling.ToolRequestError):
        validate_tool_request([], {"not": "an array"})
    with pytest.raises(tool_calling.ToolRequestError, match="'known_tools'"):
        validate_tool_request([], None, known_tools={"not": "an array"})


def test_schema_violations_are_typed_but_not_validated(tmp_path):
    """The server types arguments from the schema; it does not enforce enums,
    required fields or JSON types of quoted values. Declared and known tools
    behave the same."""
    known = _gemma_known_config(tmp_path, known=[_volume_tool()])
    declared = _gemma_known_config(tmp_path, tools=[_volume_tool()])
    for config in (known, declared):
        parsed = parse_assistant_output(
            'call:set_volume{mode:<|"|>deafening<|"|>,extra:1}', config,
            str(tmp_path))
        assert json.loads(parsed.tool_calls[0].arguments) == {
            "mode": "deafening",
            "extra": 1,
        }


class _FakeRenderModule:

    class ToolDefinition:
        pass

    class ToolChoice:
        pass

    class ToolChoiceMode:
        NONE = "NONE"
        AUTO = "AUTO"
        REQUIRED = "REQUIRED"
        FUNCTION = "FUNCTION"


def _render_inputs(config):
    from tensorrt_edgellm.server.runtime.engine import (
        _convert_tool_choice_to_cpp, _convert_tools_to_cpp)
    rt = _FakeRenderModule
    choice = _convert_tool_choice_to_cpp(rt, config)
    return ([vars(tool) for tool in _convert_tools_to_cpp(rt, config)],
            (choice.mode, choice.function_name),
            tool_calling.inject_tool_requirement([{
                "role": "user",
                "content": "Go"
            }], config), config.parallel_tool_calls)


def test_render_inputs_do_not_depend_on_known_tools():
    """Everything the chat template receives comes from ``tools`` and
    ``tool_choice``; adding, removing or reordering known tools changes no
    render input."""
    weather = _function_tool("get_weather", {"city": {"type": "string"}})
    known = [_volume_tool(), _lights_tool(), weather]
    messages = [{"role": "user", "content": "Go"}]

    def render(tools, known_tools, tool_choice=None):
        return _render_inputs(
            validate_tool_request(messages,
                                  tools,
                                  tool_choice,
                                  known_tools=known_tools))

    for tools, choice in (([], None), ([weather], None),
                          ([weather], "required"), ([weather], "none")):
        rest = [tool for tool in known if tool not in tools]
        baseline = render(tools, None, choice)
        assert render(tools, rest, choice) == baseline
        assert render(tools, list(reversed(rest)), choice) == baseline
        assert render(tools, rest[1:], choice) == baseline
    assert render([], None)[:2] == ([], ("NONE", ""))
    assert render([weather], None)[1] == ("AUTO", "")
    assert [tool["name"]
            for tool in render([weather], known[:2])[0]] == ["get_weather"]
