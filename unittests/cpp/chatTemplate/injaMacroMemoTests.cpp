/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "chatTemplate/chatTemplate.h"
#include "chatTemplate/injaMacroMemo.h"
#include "chatTemplate/injaRenderer.h"

#include "platformCompat.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

using namespace trt_edgellm;

namespace
{
//! Sets EDGELLM_PROMPT_CACHE for the scope; templates read it when they load.
class PromptCacheEnvironment
{
public:
    explicit PromptCacheEnvironment(char const* value)
    {
        if (char const* const previous = std::getenv("EDGELLM_PROMPT_CACHE"))
        {
            mPrevious = previous;
        }
        if (value == nullptr)
        {
            test::unsetEnv("EDGELLM_PROMPT_CACHE");
        }
        else
        {
            test::setEnv("EDGELLM_PROMPT_CACHE", value);
        }
    }

    ~PromptCacheEnvironment()
    {
        if (mPrevious)
        {
            test::setEnv("EDGELLM_PROMPT_CACHE", mPrevious->c_str());
        }
        else
        {
            test::unsetEnv("EDGELLM_PROMPT_CACHE");
        }
    }

private:
    std::optional<std::string> mPrevious;
};

std::filesystem::path writeTemplate(std::string const& name, std::string const& source)
{
    auto const dir = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "chat_template.jinja") << source;
    return dir;
}

// The tool-declaration macros of a provider template, reduced: recursion, namespaces, dictsort, loops.
constexpr char kToolTemplate[] = R"JINJA({%- macro fmt(value, quote=true) -%}
{%- if value is mapping -%}{%- set ns = namespace(first=true) -%}{
{%- for key, item in value | dictsort -%}{%- if not ns.first %},{% endif -%}{%- set ns.first = false -%}
{{ key }}:{{ fmt(item, quote) }}{%- endfor -%}}
{%- elif value is string -%}{{ '"' + value + '"' if quote else value }}
{%- elif value is sequence -%}[{%- for item in value -%}{{ fmt(item, quote) }}{%- if not loop.last %},{% endif -%}{%- endfor -%}]
{%- else -%}{{ value }}{%- endif -%}
{%- endmacro -%}
{%- macro declare(tool) -%}<tool>{{ tool['function']['name'] }}{{ fmt(tool['function']['parameters']) }}</tool>{%- endmacro -%}
{{- bos_token -}}{%- for tool in tools -%}{{ declare(tool) | trim }}{%- endfor -%}
{%- for message in messages -%}<{{ message['role'] }}>{{ message['content'] }}{%- endfor -%})JINJA";

rt::ToolDefinition tool(std::string name, std::string parameters)
{
    rt::ToolDefinition definition;
    definition.name = std::move(name);
    definition.description = "d";
    definition.parameters = std::move(parameters);
    return definition;
}
} // namespace

TEST(InjaMacroMemoTest, MemoizesOnlyMacrosWhoseOutputDependsOnTheirArguments)
{
    // Given macros that read only their arguments and locals, and macros that read a template input, the clock,
    // a caller's loop, a caller's namespace, a local not assigned on every path or another impure macro,
    auto const dir = writeTemplate("edgellm_macro_memo_purity", R"JINJA(
{%- macro pure(a, b=1) -%}{%- set x = a ~ b -%}{%- for i in range(0, 3) -%}{%- if i == 2 -%}{%- break -%}{%- endif -%}{{ x }}{{ loop.index }}{%- endfor -%}{%- endmacro -%}
{%- macro callsPure(a) -%}{{ pure(a) | trim }}{%- endmacro -%}
{%- macro readsInput(a) -%}{{ a }}{{ bos_token }}{%- endmacro -%}
{%- macro readsClock() -%}{{ strftime_now('%Y') }}{%- endmacro -%}
{%- macro readsCallerLoop() -%}{{ loop.index }}{%- endmacro -%}
{%- macro writesCallerNamespace(a) -%}{%- set ns.value = a -%}{%- endmacro -%}
{%- macro readsBeforeAssigning(a) -%}{%- if a -%}{%- set y = 1 -%}{%- endif -%}{{ y }}{%- endmacro -%}
{%- macro defaultReadsInput(a=bos_token) -%}{{ a }}{%- endmacro -%}
{%- macro callsImpure(a) -%}{{ readsInput(a) }}{%- endmacro -%}
{{ pure(1) }})JINJA");
    PromptCacheEnvironment const environment{nullptr};

    // When the template loads,
    chat_template::InjaRenderer renderer;
    renderer.load(dir / "chat_template.jinja");

    // Then only the first two are memoized.
    EXPECT_EQ(renderer.memoizedMacros(), (std::vector<std::string>{"callsPure", "pure"}));
    std::filesystem::remove_all(dir);
}

TEST(InjaMacroMemoTest, DoesNotStoreACallInWhichANestedParameterWasLeftUnbound)
{
    // Given a qualifying macro that passes a missing member to a nested macro, whose parameter then resolves to
    // the template input of the same name,
    auto const dir = writeTemplate("edgellm_macro_memo_unbound", R"JINJA(
{%- macro inner(messages) -%}{{ messages[0]['content'] }}{%- endmacro -%}
{%- macro outer(a) -%}{{ inner(a['missing']) }}{%- endmacro -%}
{{ outer({}) }})JINJA");
    std::optional<chat_template::ChatTemplate> memoized;
    {
        PromptCacheEnvironment const environment{nullptr};
        memoized.emplace();
        ASSERT_TRUE(memoized->load(dir));
    }

    // When two requests with different messages are rendered,
    auto const render = [&](std::string const& text) {
        rt::LLMGenerationRequest::FormattedRequest formatted;
        EXPECT_TRUE(memoized->apply(rt::LLMGenerationRequest::Request{{rt::Message{"user", {{"text", text}}}}},
            formatted, chat_template::ChatTemplate::Options{}));
        return formatted.formattedCompleteRequest;
    };

    // Then each render follows its own input.
    EXPECT_EQ(render("first"), "first");
    EXPECT_EQ(render("second"), "second");
    std::filesystem::remove_all(dir);
}

TEST(InjaMacroMemoTest, DoesNotStoreACallWhoseDefaultLeftANestedParameterUnbound)
{
    // Given a qualifying macro whose default argument passes a missing member to a nested macro,
    auto const dir = writeTemplate("edgellm_macro_memo_unbound_default", R"JINJA(
{%- macro inner(messages) -%}{{ messages[0]['content'] }}{%- endmacro -%}
{%- macro outer(x, a=inner({}['missing'])) -%}{{ a }}{%- endmacro -%}
{{ outer(1) }})JINJA");
    std::optional<chat_template::ChatTemplate> memoized;
    {
        PromptCacheEnvironment const environment{nullptr};
        memoized.emplace();
        ASSERT_TRUE(memoized->load(dir));
    }

    // When two requests with different messages are rendered,
    auto const render = [&](std::string const& text) {
        rt::LLMGenerationRequest::FormattedRequest formatted;
        EXPECT_TRUE(memoized->apply(rt::LLMGenerationRequest::Request{{rt::Message{"user", {{"text", text}}}}},
            formatted, chat_template::ChatTemplate::Options{}));
        return formatted.formattedCompleteRequest;
    };

    // Then each render follows its own input.
    EXPECT_EQ(render("first"), "first");
    EXPECT_EQ(render("second"), "second");
    std::filesystem::remove_all(dir);
}

TEST(InjaMacroMemoTest, VerifyModeRejectsARememberedOutputThatDiffersFromTheRender)
{
    // Given a memo in verify mode that remembers the wrong output for a call,
    inja::Environment environment;
    inja::Template const tmpl
        = environment.parse(R"JINJA({%- macro m(x) -%}[{{ x }}]{%- endmacro -%}{{ m("a") }})JINJA");
    chat_template::InjaMacroMemo memo(tmpl, {}, true);
    std::string key;
    ASSERT_TRUE(memo.make_key(*tmpl.macro_storage.at("m"), {""}, {inja::json("a")}, key));
    memo.store(key, "[b]");

    // When the template is rendered again, then the render fails instead of using the remembered output.
    EXPECT_THROW(environment.render(tmpl, inja::json::object(), &memo), inja::RenderError);
}

TEST(InjaMacroMemoTest, DisabledByEnvironment)
{
    // Given EDGELLM_PROMPT_CACHE=0, when a template with a pure macro loads, then nothing is memoized.
    auto const dir = writeTemplate("edgellm_macro_memo_off", "{%- macro m(a) -%}{{ a }}{%- endmacro -%}{{ m(1) }}");
    PromptCacheEnvironment const environment{"0"};
    chat_template::InjaRenderer renderer;
    renderer.load(dir / "chat_template.jinja");
    EXPECT_TRUE(renderer.memoizedMacros().empty());
    std::filesystem::remove_all(dir);
}

TEST(InjaMacroMemoTest, KeysDistinguishArgumentTypesAndNames)
{
    // Given one macro, when keys are built for arguments that print alike but differ in type or binding,
    // then every key is different, and a stored output is found only under its own key.
    auto const dir = writeTemplate("edgellm_macro_memo_keys", "{%- macro m(a, b=0) -%}{{ a }}{%- endmacro -%}");
    inja::Environment environment;
    inja::Template const tmpl = environment.parse_template(dir / "chat_template.jinja");
    chat_template::InjaMacroMemo memo(tmpl, {});
    auto const& macro = *tmpl.macro_storage.at("m");

    std::vector<std::string> keys;
    for (auto const& [names, values] : std::vector<std::pair<std::vector<std::string>, std::vector<inja::json>>>{
             {{""}, {1}}, {{""}, {1U}}, {{""}, {1.0}}, {{""}, {"1"}}, {{"a"}, {1}}, {{"b"}, {1}}, {{"", ""}, {1, 0}},
             {{""}, {inja::json::array({1})}}, {{""}, {inja::json{{"k", 1}}}}, {{""}, {inja::json{{"k", "1"}}}}})
    {
        std::string key;
        ASSERT_TRUE(memo.make_key(macro, names, values, key));
        keys.push_back(key);
    }
    for (size_t i = 0; i < keys.size(); ++i)
    {
        for (size_t j = i + 1; j < keys.size(); ++j)
        {
            EXPECT_NE(keys[i], keys[j]) << i << " " << j;
        }
    }

    memo.store(keys[0], "one");
    std::string output;
    EXPECT_TRUE(memo.find(keys[0], output));
    EXPECT_EQ(output, "one");
    EXPECT_FALSE(memo.find(keys[1], output));
    std::filesystem::remove_all(dir);
}

TEST(InjaMacroMemoTest, EvictsLeastRecentlyUsedBeyondItsByteBudget)
{
    // Given a memo filled past its byte budget, when the oldest entry was not used since, then it is gone and
    // a recently used one survives.
    auto const dir = writeTemplate("edgellm_macro_memo_lru", "{%- macro m(a) -%}{{ a }}{%- endmacro -%}");
    inja::Environment environment;
    inja::Template const tmpl = environment.parse_template(dir / "chat_template.jinja");
    chat_template::InjaMacroMemo memo(tmpl, {});
    std::string const value(chat_template::InjaMacroMemo::kMaxBytes / 8, 'x');
    std::string output;
    memo.store("first", value);
    memo.store("second", value);
    for (int i = 0; i < 6; ++i)
    {
        ASSERT_TRUE(memo.find("first", output));
        memo.store("filler" + std::to_string(i), value);
    }
    EXPECT_TRUE(memo.find("first", output));
    EXPECT_FALSE(memo.find("second", output));
    std::filesystem::remove_all(dir);
}

TEST(InjaMacroMemoTest, MemoizedRendersEqualUncachedRendersInVerifyMode)
{
    // Given the same provider template loaded with the memo in verify mode and with it off,
    auto const dir = writeTemplate("edgellm_macro_memo_verify", kToolTemplate);
    std::optional<chat_template::ChatTemplate> verified;
    {
        PromptCacheEnvironment const environment{"verify"};
        verified.emplace();
        ASSERT_TRUE(verified->load(dir, "<bos>"));
    }
    chat_template::ChatTemplate plain;
    {
        PromptCacheEnvironment const environment{"0"};
        ASSERT_TRUE(plain.load(dir, "<bos>"));
    }

    // When requests that share tools in varying order and differ in their messages are rendered in turn,
    std::vector<rt::ToolDefinition> const tools{
        tool("light", R"({"type":"object","properties":{"room":{"type":"string"}}})"),
        tool("move",
            R"({"type":"object","properties":{"to":{"type":"array","items":{"type":"number"}},"fast":{"type":"boolean"}}})"),
        tool("say", R"({"type":"object","properties":{"text":{"type":"string","enum":["a","1"]}}})"),
        tool("noop", R"({})")};
    for (int round = 0; round < 12; ++round)
    {
        chat_template::ChatTemplate::Options options;
        for (size_t index = 0; index < tools.size(); ++index)
        {
            if ((round + static_cast<int>(index)) % 3 != 0)
            {
                options.tools.push_back(tools[(index + static_cast<size_t>(round)) % tools.size()]);
            }
        }
        rt::LLMGenerationRequest::Request const request{
            {rt::Message{"system", {{"text", "s"}}}, rt::Message{"user", {{"text", "turn " + std::to_string(round)}}}}};
        rt::LLMGenerationRequest::FormattedRequest memoized;
        rt::LLMGenerationRequest::FormattedRequest uncached;

        // Then verify mode accepts every render, and the prompt equals the uncached one.
        ASSERT_TRUE(verified->apply(request, memoized, options));
        ASSERT_TRUE(plain.apply(request, uncached, options));
        EXPECT_EQ(memoized.formattedCompleteRequest, uncached.formattedCompleteRequest);
        EXPECT_EQ(memoized.formattedSystemPrompt, uncached.formattedSystemPrompt);
    }
    std::filesystem::remove_all(dir);
}
