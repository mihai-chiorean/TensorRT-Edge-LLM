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

#include "encodeCache.h"

#include <algorithm>

namespace trt_edgellm
{
namespace tokenizer
{

size_t EncodeCache::reuse(std::string const& text, std::vector<PartitionSpan> const& spans, std::vector<Rank>& ids,
    std::vector<size_t>& idEnds)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto best = mEntries.end();
    size_t bestCount = 0;
    for (auto entry = mEntries.begin(); entry != mEntries.end(); ++entry)
    {
        size_t const sharedBytes = static_cast<size_t>(
            std::mismatch(text.begin(), text.end(), entry->text.begin(), entry->text.end()).first - text.begin());
        size_t const limit = std::min(spans.size(), entry->spans.size());
        size_t count = 0;
        while (count < limit && spans[count] == entry->spans[count]
            && static_cast<size_t>(spans[count].offset) + static_cast<size_t>(spans[count].length) <= sharedBytes)
        {
            ++count;
        }
        if (count > bestCount)
        {
            best = entry;
            bestCount = count;
        }
    }
    if (bestCount == 0)
    {
        return 0;
    }
    ids.insert(
        ids.end(), best->ids.begin(), best->ids.begin() + static_cast<std::ptrdiff_t>(best->idEnds[bestCount - 1]));
    idEnds.assign(best->idEnds.begin(), best->idEnds.begin() + static_cast<std::ptrdiff_t>(bestCount));
    mEntries.splice(mEntries.begin(), mEntries, best);
    return bestCount;
}

void EncodeCache::remember(
    std::string text, std::vector<PartitionSpan> spans, std::vector<size_t> idEnds, std::vector<Rank> ids)
{
    std::lock_guard<std::mutex> lock(mMutex);
    auto const same
        = std::find_if(mEntries.begin(), mEntries.end(), [&](Entry const& entry) { return entry.text == text; });
    if (same != mEntries.end())
    {
        mEntries.splice(mEntries.begin(), mEntries, same);
        return;
    }
    mEntries.push_front(Entry{std::move(text), std::move(spans), std::move(idEnds), std::move(ids)});
    if (mEntries.size() > kMaxEntries)
    {
        mEntries.pop_back();
    }
}

} // namespace tokenizer
} // namespace trt_edgellm
