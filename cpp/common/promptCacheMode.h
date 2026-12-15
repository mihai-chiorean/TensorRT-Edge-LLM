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

#include <cstdlib>
#include <string_view>

namespace trt_edgellm
{

//! How the chat-template macro memo and the tokenizer's prefix reuse behave.
enum class PromptCacheMode
{
    kOff,    //!< Always render and tokenize the whole prompt.
    kOn,     //!< Reuse earlier work where it is provably identical.
    kVerify, //!< Reuse, also recompute each reused macro output or token run, and fail the request on a difference.
};

//! Reads EDGELLM_PROMPT_CACHE: "0" turns the caches off, "verify" checks every use, anything else (or unset) is on.
//! Templates and tokenizers read it once, when they load.
inline PromptCacheMode promptCacheModeFromEnvironment()
{
    char const* const value = std::getenv("EDGELLM_PROMPT_CACHE");
    if (value == nullptr)
    {
        return PromptCacheMode::kOn;
    }
    std::string_view const mode{value};
    if (mode == "0")
    {
        return PromptCacheMode::kOff;
    }
    return mode == "verify" ? PromptCacheMode::kVerify : PromptCacheMode::kOn;
}

} // namespace trt_edgellm
