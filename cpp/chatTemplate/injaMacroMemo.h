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

#pragma once

#include <inja/inja.hpp>

#include <cstddef>
#include <list>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trt_edgellm::chat_template
{

//! Remembers the output of provider-template macro calls whose output is a function of their arguments alone.
//!
//! A macro qualifies when its body, its default arguments and every macro it calls read no variable other than
//! a parameter, a loop variable of a loop inside the macro, or a name the macro assigned earlier on every path
//! to the read; write nothing a caller can observe; call only callbacks that are pure functions of their
//! arguments; and use no include, extends, block, super(), exists() or computed member access. The renderer
//! restores every name a macro binds when the call returns, so such a call reads only its arguments. The one
//! exception, a nested call with an undefined argument, leaves a parameter unbound; the renderer does not store
//! a call during which that happened. A key carries the macro and every argument name, type and value exactly.
class InjaMacroMemo final : public inja::MacroMemo
{
public:
    //! @param pureCallbacks names of registered callbacks whose result depends on their arguments alone.
    //! @param verify render every hit anyway and fail the render when it differs from the remembered output.
    InjaMacroMemo(inja::Template const& tmpl, std::set<std::string> const& pureCallbacks, bool verify = false);

    bool memoizes(inja::MacroStatementNode const& macro, inja::json const& dataInput) const override;
    bool make_key(inja::MacroStatementNode const& macro, std::vector<std::string> const& argumentNames,
        std::vector<inja::json> const& arguments, std::string& key) const override;
    bool find(std::string const& key, std::string& output) override;
    void store(std::string key, std::string const& output) override;
    bool verifies() const override
    {
        return mVerify;
    }

    //! Names of the macros that qualify, for diagnostics and tests.
    std::vector<std::string> memoizedMacros() const;

    static constexpr size_t kMaxBytes = size_t{1} << 20;
    static constexpr size_t kMaxEntries = 1024;

private:
    struct MacroInfo
    {
        bool pure{false};
        //! Locals read through a dotted path; such a lookup falls back to the template input when the local
        //! lacks the member, so these names must not be top-level input keys.
        std::set<std::string> dottedRoots;
    };

    std::unordered_map<inja::MacroStatementNode const*, MacroInfo> mMacros;
    bool mVerify{false};

    using Entry = std::pair<std::string, std::string>;
    std::mutex mMutex;
    std::list<Entry> mEntries;
    //! Keys view the strings held by mEntries, whose nodes do not move.
    std::unordered_map<std::string_view, std::list<Entry>::iterator> mIndex;
    size_t mBytes{0};
};

} // namespace trt_edgellm::chat_template
