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

#include "injaMacroMemo.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace trt_edgellm::chat_template
{
namespace
{
using Op = inja::FunctionStorage::Operation;

std::string rootOf(std::string const& name)
{
    return name.substr(0, name.find('.'));
}

//! Checks one macro body against the rules in InjaMacroMemo's class comment.
class PurityCheck final : public inja::NodeVisitor
{
public:
    explicit PurityCheck(std::set<std::string> const& pureCallbacks)
        : mPureCallbacks(pureCallbacks)
    {
    }

    bool pure{true};
    std::set<std::string> callees;
    std::set<std::string> dottedRoots;

    void checkMacro(inja::MacroStatementNode const& macro)
    {
        // A default can run while a later parameter is still unbound, so defaults may read nothing.
        for (auto const& parameter : macro.parameters)
        {
            if (parameter.default_value)
            {
                mBound.clear();
                parameter.default_value->accept(*this);
            }
        }
        mBound.clear();
        for (auto const& parameter : macro.parameters)
        {
            mBound.insert(parameter.name);
        }
        macro.body.accept(*this);
    }

    void visit(inja::BlockNode const& node) override
    {
        for (auto const& child : node.nodes)
        {
            child->accept(*this);
        }
    }

    void visit(inja::TextNode const&) override {}
    void visit(inja::ExpressionNode const&) override {}
    void visit(inja::LiteralNode const&) override {}

    void visit(inja::DataNode const& node) override
    {
        std::string const root = rootOf(node.name);
        if (mBound.count(root) == 0)
        {
            pure = false;
        }
        else if (root.size() != node.name.size())
        {
            dottedRoots.insert(root);
        }
    }

    void visit(inja::FunctionNode const& node) override
    {
        switch (node.operation)
        {
        case Op::Exists:
        case Op::Super:
        case Op::AtId:
        case Op::None: pure = false; break;
        case Op::Callback:
            if (mPureCallbacks.count(node.name) == 0)
            {
                pure = false;
            }
            break;
        case Op::MacroCall: callees.insert(node.name); break;
        default: break;
        }
        for (auto const& argument : node.arguments)
        {
            argument->accept(*this);
        }
    }

    void visit(inja::ExpressionListNode const& node) override
    {
        if (node.root)
        {
            node.root->accept(*this);
        }
    }

    void visit(inja::StatementNode const&) override {}
    void visit(inja::ForStatementNode const&) override {}

    void visit(inja::ForArrayStatementNode const& node) override
    {
        visitLoop(node, {node.value});
    }

    void visit(inja::ForObjectStatementNode const& node) override
    {
        visitLoop(node, {node.key, node.value});
    }

    void visit(inja::IfStatementNode const& node) override
    {
        node.condition.accept(*this);
        auto const bound = mBound;
        node.true_statement.accept(*this);
        mBound = bound;
        node.false_statement.accept(*this);
        mBound = bound;
    }

    void visit(inja::IncludeStatementNode const&) override
    {
        pure = false;
    }

    void visit(inja::ExtendsStatementNode const&) override
    {
        pure = false;
    }

    void visit(inja::BlockStatementNode const&) override
    {
        pure = false;
    }

    void visit(inja::SetStatementNode const& node) override
    {
        node.expression.accept(*this);
        bind(node.key);
    }

    void visit(inja::SetBlockStatementNode const& node) override
    {
        node.body.accept(*this);
        bind(node.key);
    }

    // A nested definition runs nothing where it stands.
    void visit(inja::MacroStatementNode const&) override {}

    void visit(inja::LoopControlStatementNode const&) override
    {
        // Outside a loop of its own, break/continue would end the caller's loop.
        if (mLoopDepth == 0)
        {
            pure = false;
        }
    }

private:
    void visitLoop(inja::ForStatementNode const& node, std::vector<std::string> const& variables)
    {
        node.condition.accept(*this);
        auto const bound = mBound;
        mBound.insert(variables.begin(), variables.end());
        if (node.has_filter)
        {
            node.filter.accept(*this);
        }
        mBound.insert("loop");
        ++mLoopDepth;
        node.body.accept(*this);
        --mLoopDepth;
        mBound = bound;
    }

    void bind(std::string const& key)
    {
        std::string const root = rootOf(key);
        if (root.size() == key.size())
        {
            mBound.insert(key);
        }
        else if (mBound.count(root) == 0)
        {
            // A member write into a name the macro does not own would outlive the call.
            pure = false;
        }
    }

    std::set<std::string> const& mPureCallbacks;
    std::set<std::string> mBound;
    int mLoopDepth{0};
};

template <typename T>
void appendRaw(std::string& out, T value)
{
    char bytes[sizeof(T)];
    std::memcpy(bytes, &value, sizeof(T));
    out.append(bytes, sizeof(T));
}

void appendString(std::string& out, std::string const& value)
{
    appendRaw<uint64_t>(out, value.size());
    out.append(value);
}

//! An injective encoding: the type tag keeps 1, 1u, 1.0 and "1" apart, and lengths keep boundaries unambiguous.
bool appendValue(std::string& out, inja::json const& value)
{
    switch (value.type())
    {
    case inja::json::value_t::null: out.push_back('n'); return true;
    case inja::json::value_t::boolean: out.push_back(value.get<bool>() ? 't' : 'f'); return true;
    case inja::json::value_t::number_integer:
        out.push_back('i');
        appendRaw(out, value.get<inja::json::number_integer_t>());
        return true;
    case inja::json::value_t::number_unsigned:
        out.push_back('u');
        appendRaw(out, value.get<inja::json::number_unsigned_t>());
        return true;
    case inja::json::value_t::number_float:
        out.push_back('d');
        appendRaw(out, value.get<inja::json::number_float_t>());
        return true;
    case inja::json::value_t::string:
        out.push_back('s');
        appendString(out, value.get_ref<inja::json::string_t const&>());
        return true;
    case inja::json::value_t::array:
        out.push_back('a');
        appendRaw<uint64_t>(out, value.size());
        for (auto const& item : value)
        {
            if (!appendValue(out, item))
            {
                return false;
            }
        }
        return true;
    case inja::json::value_t::object:
        out.push_back('o');
        appendRaw<uint64_t>(out, value.size());
        for (auto it = value.begin(); it != value.end(); ++it)
        {
            appendString(out, it.key());
            if (!appendValue(out, it.value()))
            {
                return false;
            }
        }
        return true;
    default: return false;
    }
}
} // namespace

InjaMacroMemo::InjaMacroMemo(inja::Template const& tmpl, std::set<std::string> const& pureCallbacks, bool verify)
    : mVerify(verify)
{
    std::unordered_map<inja::MacroStatementNode const*, std::set<std::string>> callees;
    for (auto const& [name, macro] : tmpl.macro_storage)
    {
        PurityCheck check(pureCallbacks);
        check.checkMacro(*macro);
        mMacros[macro.get()] = MacroInfo{check.pure, std::move(check.dottedRoots)};
        callees[macro.get()] = std::move(check.callees);
    }

    // Greatest fixed point: a macro stays pure while every macro it calls exists and stays pure.
    bool changed = true;
    while (changed)
    {
        changed = false;
        for (auto& [macro, info] : mMacros)
        {
            for (auto const& calleeName : callees[macro])
            {
                auto const callee = tmpl.macro_storage.find(calleeName);
                MacroInfo const* const calleeInfo
                    = callee == tmpl.macro_storage.end() ? nullptr : &mMacros.at(callee->second.get());
                if (calleeInfo == nullptr || !calleeInfo->pure)
                {
                    changed = changed || info.pure;
                    info.pure = false;
                }
                else
                {
                    size_t const before = info.dottedRoots.size();
                    info.dottedRoots.insert(calleeInfo->dottedRoots.begin(), calleeInfo->dottedRoots.end());
                    changed = changed || info.dottedRoots.size() != before;
                }
            }
        }
    }
}

bool InjaMacroMemo::memoizes(inja::MacroStatementNode const& macro, inja::json const& dataInput) const
{
    auto const info = mMacros.find(&macro);
    if (info == mMacros.end() || !info->second.pure)
    {
        return false;
    }
    for (auto const& root : info->second.dottedRoots)
    {
        if (dataInput.is_object() && dataInput.contains(root))
        {
            return false;
        }
    }
    return true;
}

bool InjaMacroMemo::make_key(inja::MacroStatementNode const& macro, std::vector<std::string> const& argumentNames,
    std::vector<inja::json> const& arguments, std::string& key) const
{
    key.clear();
    appendRaw(key, reinterpret_cast<uintptr_t>(&macro));
    appendRaw<uint64_t>(key, arguments.size());
    for (size_t index = 0; index < arguments.size(); ++index)
    {
        appendString(key, index < argumentNames.size() ? argumentNames[index] : std::string{});
        if (!appendValue(key, arguments[index]))
        {
            return false;
        }
    }
    return true;
}

bool InjaMacroMemo::find(std::string const& key, std::string& output)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto const entry = mIndex.find(std::string_view{key});
    if (entry == mIndex.end())
    {
        return false;
    }
    mEntries.splice(mEntries.begin(), mEntries, entry->second);
    output = entry->second->second;
    return true;
}

void InjaMacroMemo::store(std::string key, std::string const& output)
{
    size_t const bytes = key.size() + output.size();
    if (bytes > kMaxBytes / 4)
    {
        return;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    if (mIndex.count(std::string_view{key}) != 0)
    {
        return;
    }
    mEntries.emplace_front(std::move(key), output);
    mIndex.emplace(std::string_view{mEntries.front().first}, mEntries.begin());
    mBytes += bytes;
    while (mBytes > kMaxBytes || mEntries.size() > kMaxEntries)
    {
        auto const& oldest = mEntries.back();
        mBytes -= oldest.first.size() + oldest.second.size();
        mIndex.erase(std::string_view{oldest.first});
        mEntries.pop_back();
    }
}

std::vector<std::string> InjaMacroMemo::memoizedMacros() const
{
    std::vector<std::string> names;
    for (auto const& [macro, info] : mMacros)
    {
        if (info.pure)
        {
            names.push_back(macro->name);
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

} // namespace trt_edgellm::chat_template
