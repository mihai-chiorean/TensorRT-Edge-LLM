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

#include "platformCompat.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>

#include "tokenizer/encodeCache.h"
#include "tokenizer/tokenizer.h"

using namespace trt_edgellm;
using tokenizer::PartitionSpan;
using Ids = std::vector<tokenizer::Rank>;

namespace
{
//! A byte-level BPE whose merges span several characters, with added tokens that share leading characters.
std::filesystem::path writeMergingTokenizer()
{
    auto const dir = std::filesystem::temp_directory_path() / "edgellm_tok_encode_cache";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "tokenizer.json") << R"JSON({
  "model": {"type": "BPE", "vocab": {
    "a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4, "ba": 5, "<turn>": 10, "<turn|>": 11, "<tu": 12
  }, "merges": ["a b", "ab c", "b a"]},
  "added_tokens": [
    {"id": 10, "content": "<turn>", "special": true},
    {"id": 11, "content": "<turn|>", "special": true}
  ],
  "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "Isolated"}
})JSON";
    std::ofstream(dir / "tokenizer_config.json") << "{}";
    return dir;
}

std::unique_ptr<tokenizer::Tokenizer> loadTokenizer(std::filesystem::path const& dir, char const* cacheMode)
{
    std::optional<std::string> previous;
    if (char const* const value = std::getenv("EDGELLM_PROMPT_CACHE"))
    {
        previous = value;
    }
    if (cacheMode == nullptr)
    {
        test::unsetEnv("EDGELLM_PROMPT_CACHE");
    }
    else
    {
        test::setEnv("EDGELLM_PROMPT_CACHE", cacheMode);
    }
    auto tok = std::make_unique<tokenizer::Tokenizer>();
    bool const loaded = tok->loadFromHF(dir);
    if (previous)
    {
        test::setEnv("EDGELLM_PROMPT_CACHE", previous->c_str());
    }
    else
    {
        test::unsetEnv("EDGELLM_PROMPT_CACHE");
    }
    return loaded ? std::move(tok) : nullptr;
}

std::string repeat(std::string const& unit, int count)
{
    std::string text;
    for (int i = 0; i < count; ++i)
    {
        text += unit;
    }
    return text;
}
} // namespace

TEST(EncodeCacheTest, ReusesLeadingPartitionsWithTheSameSpanAndBytes)
{
    // Given a remembered encoding of "abc<turn>ab" split into raw [0,3), added [3,9) and raw [9,11),
    tokenizer::EncodeCache cache;
    std::vector<PartitionSpan> const spans{{0, 3, -1}, {3, 6, 10}, {9, 2, -1}};
    cache.remember("abc<turn>ab", spans, {1, 2, 3}, {4, 10, 3});

    // When a text shares all three partitions, only the first two, or only the bytes of a partition that grew,
    auto const reuse = [&](std::string const& text, std::vector<PartitionSpan> const& textSpans) {
        Ids ids;
        std::vector<size_t> idEnds;
        size_t const count = cache.reuse(text, textSpans, ids, idEnds);
        EXPECT_EQ(idEnds.size(), count);
        return std::make_pair(count, ids);
    };

    // Then reuse covers exactly the partitions with the same span, kind and bytes.
    EXPECT_EQ(reuse("abc<turn>ab", spans), std::make_pair(size_t{3}, Ids{4, 10, 3}));
    EXPECT_EQ(reuse("abc<turn>ba", spans), std::make_pair(size_t{2}, Ids{4, 10}));
    EXPECT_EQ(reuse("abc<turn>abc", {{0, 3, -1}, {3, 6, 10}, {9, 3, -1}}), std::make_pair(size_t{2}, Ids{4, 10}));
    EXPECT_EQ(reuse("abc<turn|>", {{0, 3, -1}, {3, 7, 11}}), std::make_pair(size_t{1}, Ids{4}));
    EXPECT_EQ(reuse("acc<turn>ab", spans), std::make_pair(size_t{0}, Ids{}));
}

TEST(EncodeCacheTest, KeepsOnlyTheMostRecentEntries)
{
    // Given more distinct encodings than the cache holds, when the oldest is looked up, then it is gone, and the
    // entry just used survives the next insertions.
    tokenizer::EncodeCache cache;
    auto const text = [](size_t i) { return "t" + std::to_string(i); };
    for (size_t i = 0; i <= tokenizer::EncodeCache::kMaxEntries; ++i)
    {
        cache.remember(text(i), {{0, 2, -1}}, {1}, {static_cast<tokenizer::Rank>(i)});
    }
    Ids ids;
    std::vector<size_t> idEnds;
    EXPECT_EQ(cache.reuse(text(0), {{0, 2, -1}}, ids, idEnds), 0U);
    EXPECT_EQ(cache.reuse(text(1), {{0, 2, -1}}, ids, idEnds), 1U);
    cache.remember("u0", {{0, 2, -1}}, {1}, {0});
    cache.remember("u1", {{0, 2, -1}}, {1}, {0});
    EXPECT_EQ(cache.reuse(text(1), {{0, 2, -1}}, ids, idEnds), 1U);
}

TEST(EncodeCacheTest, PromptsThatShareAPrefixEncodeAsWithoutTheCache)
{
    // Given a tokenizer with prefix reuse in verify mode and one without it,
    auto const dir = writeMergingTokenizer();
    auto const cached = loadTokenizer(dir, "verify");
    auto const plain = loadTokenizer(dir, "0");
    ASSERT_NE(cached, nullptr);
    ASSERT_NE(plain, nullptr);

    // When prompts are encoded in turn whose differences sit at, inside and across partition boundaries: an
    // appended turn, a raw partition that grows or shrinks, an added token completed or broken across the old
    // end, a change in the middle, and long and short texts,
    std::string const prefix = repeat("abc ab<turn>ba c<turn|>", 80);
    std::vector<std::string> const texts{prefix, prefix + "ab", prefix + "abc", prefix + "ab", prefix + "<tu",
        prefix + "<turn>ab", prefix + "<turn|>", prefix.substr(0, prefix.size() - 3), prefix + " ab c abc",
        repeat("abc ab<turn>ba c<turn|>", 40) + "cc" + repeat("abc ab<turn>ba c<turn|>", 40), prefix + prefix,
        "abc<turn>", prefix};

    // Then every encoding equals the uncached one, and verify mode accepts every reuse.
    for (auto const& text : texts)
    {
        Ids const expected = plain->encode(text, /*addBos=*/false);
        ASSERT_FALSE(expected.empty());
        EXPECT_EQ(cached->encode(text, /*addBos=*/false), expected) << text.size();
    }
    std::filesystem::remove_all(dir);
}
