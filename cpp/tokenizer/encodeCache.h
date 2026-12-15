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

#include "tokenEncoder.h"

#include <cstddef>
#include <list>
#include <mutex>
#include <string>
#include <vector>

namespace trt_edgellm
{
namespace tokenizer
{

//! One partition of a text as Tokenizer::encode splits it at added tokens.
struct PartitionSpan
{
    int offset;
    int length;
    Rank token; //!< The added token's id, or -1 for raw text.

    bool operator==(PartitionSpan const& other) const noexcept
    {
        return offset == other.offset && length == other.length && token == other.token;
    }
};

//! Recent encodings, reused partition by partition.
//!
//! Tokenizer::encode turns each partition into ids on its own: an added token becomes its id, and raw text goes
//! through the normalizer, pre-tokenizer and BPE with no input but the partition's bytes. A partition that has the
//! same span, the same kind and the same bytes as in an earlier encoding therefore has the same ids. Reuse stops
//! at the first partition that differs; the rest is encoded as usual.
class EncodeCache
{
public:
    static constexpr size_t kMinTextBytes = 1024;
    static constexpr size_t kMaxTextBytes = 256 * 1024;
    static constexpr size_t kMaxEntries = 4;

    //! Appends to @p ids the ids of the longest run of leading partitions that a remembered encoding shares with
    //! @p text, and to @p idEnds each of those partitions' end in @p ids counted from the first appended id.
    //! @return The number of partitions covered.
    size_t reuse(std::string const& text, std::vector<PartitionSpan> const& spans, std::vector<Rank>& ids,
        std::vector<size_t>& idEnds);

    //! @param idEnds each partition's end in @p ids.
    void remember(
        std::string text, std::vector<PartitionSpan> spans, std::vector<size_t> idEnds, std::vector<Rank> ids);

private:
    struct Entry
    {
        std::string text;
        std::vector<PartitionSpan> spans;
        std::vector<size_t> idEnds;
        std::vector<Rank> ids;
    };

    std::mutex mMutex;
    std::list<Entry> mEntries; //!< Most recently used first.
};

} // namespace tokenizer
} // namespace trt_edgellm
