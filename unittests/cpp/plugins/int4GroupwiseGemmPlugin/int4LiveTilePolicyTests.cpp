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

#include "plugins/int4GroupwiseGemmPluginV2/int4LiveTilePolicy.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <set>
#include <tuple>

namespace trt_edgellm::plugins
{
namespace
{

// The variants build_cutedsl.py compiles for the int4_fp16_gemm group.
constexpr std::array<Int4GemmTile, 16> kCompiledTiles{
    {{16, 3, 1}, {16, 4, 1}, {16, 4, 2}, {16, 4, 4}, {32, 2, 1}, {32, 3, 2}, {32, 3, 4}, {32, 4, 1}, {64, 2, 1},
        {64, 3, 1}, {64, 3, 4}, {64, 4, 2}, {64, 4, 4}, {128, 2, 1}, {128, 2, 4}, {128, 4, 1}}};

bool isCompiled(Int4GemmTile const& tile)
{
    for (Int4GemmTile const& compiled : kCompiledTiles)
    {
        if (compiled == tile)
        {
            return true;
        }
    }
    return false;
}

constexpr std::array<Int4LiveTileRow, 4> kRows{{
    {1024, 512, 32, 16, {16, 4, 1}},
    {1024, 512, 32, 32, {32, 4, 1}},
    {1024, 512, 32, kInt4LiveTileOpenEnded, {64, 3, 1}},
    {512, 1024, 128, kInt4LiveTileOpenEnded, {32, 3, 2}},
}};
constexpr Int4LiveTileTable kTable{kRows.data(), kRows.size()};

TEST(Int4LiveTilePolicyTest, RowRangesAreInclusiveOfMaxM)
{
    for (int32_t const m : {1, 12, 16})
    {
        Int4GemmTile const* const tile = int4LiveTileSelect(kTable, 1024, 512, 32, m);
        ASSERT_NE(tile, nullptr);
        EXPECT_EQ(tile->bM, 16) << m;
    }
    for (int32_t const m : {17, 24, 32})
    {
        Int4GemmTile const* const tile = int4LiveTileSelect(kTable, 1024, 512, 32, m);
        ASSERT_NE(tile, nullptr);
        EXPECT_EQ(tile->bM, 32) << m;
    }
    for (int32_t const m : {33, 8192, kInt4LiveTileOpenEnded})
    {
        Int4GemmTile const* const tile = int4LiveTileSelect(kTable, 1024, 512, 32, m);
        ASSERT_NE(tile, nullptr);
        EXPECT_EQ(tile->bM, 64) << m;
    }
}

TEST(Int4LiveTilePolicyTest, ShapeAndGroupSizeMustMatch)
{
    EXPECT_EQ(int4LiveTileSelect(kTable, 1024, 512, 128, 12), nullptr);
    EXPECT_EQ(int4LiveTileSelect(kTable, 512, 512, 32, 12), nullptr);
    EXPECT_EQ(int4LiveTileSelect(kTable, 1024, 1024, 32, 12), nullptr);
    Int4GemmTile const* const tile = int4LiveTileSelect(kTable, 512, 1024, 128, 12);
    ASSERT_NE(tile, nullptr);
    EXPECT_TRUE(*tile == (Int4GemmTile{32, 3, 2}));
}

constexpr int64_t kGiB{int64_t{1} << 30};
// Values read on the boards: AGX Orin 32 GB devkit 16 SMs and 32,092,401,664 B; Orin NX 16 GB 8 SMs and
// 16,288,133,120 B.
constexpr Int4LiveTileDevice kAgxOrin32{87, 16, 32092401664};
constexpr Int4LiveTileDevice kAgxOrin64{87, 16, 64 * kGiB};
constexpr Int4LiveTileDevice kOrinNx16{87, 8, 16288133120};

std::set<std::tuple<int32_t, int32_t, int32_t>> shapesOf(Int4LiveTileTable table)
{
    std::set<std::tuple<int32_t, int32_t, int32_t>> shapes;
    for (size_t i = 0; i < table.count; ++i)
    {
        shapes.insert({table.rows[i].n, table.rows[i].k, table.rows[i].groupSize});
    }
    return shapes;
}

void expectWellFormed(Int4LiveTileTable table)
{
    ASSERT_GT(table.count, 0u);
    std::set<std::tuple<int32_t, int32_t, int32_t>> closedShapes;
    for (size_t i = 0; i < table.count; ++i)
    {
        Int4LiveTileRow const& row = table.rows[i];
        auto const shape = std::make_tuple(row.n, row.k, row.groupSize);
        EXPECT_GT(row.n, 0);
        EXPECT_EQ(row.k % 64, 0);
        EXPECT_TRUE(row.groupSize == 32 || row.groupSize % 64 == 0);
        EXPECT_TRUE(isCompiled(row.tile)) << "row " << i;
        EXPECT_EQ((row.k / 64) % row.tile.splitK, 0) << "row " << i;
        EXPECT_EQ(closedShapes.count(shape), 0u) << "rows of one shape must be contiguous, row " << i;
        bool const sameAsPrevious
            = i > 0 && shape == std::make_tuple(table.rows[i - 1].n, table.rows[i - 1].k, table.rows[i - 1].groupSize);
        if (sameAsPrevious)
        {
            EXPECT_GT(row.maxM, table.rows[i - 1].maxM) << "row " << i;
            EXPECT_FALSE(row.tile == table.rows[i - 1].tile) << "adjacent ranges must differ, row " << i;
        }
        else
        {
            EXPECT_GE(row.maxM, 1) << "row " << i;
        }
        bool const lastOfShape = i + 1 == table.count
            || shape != std::make_tuple(table.rows[i + 1].n, table.rows[i + 1].k, table.rows[i + 1].groupSize);
        if (lastOfShape)
        {
            EXPECT_EQ(row.maxM, kInt4LiveTileOpenEnded) << "row " << i;
            closedShapes.insert(shape);
        }
    }
}

void expectCoversGemma4E4BGroup32Decoder(Int4LiveTileTable table)
{
    constexpr std::array<std::array<int32_t, 2>, 12> kShapes{
        {{10240, 2560}, {2560, 10240}, {2048, 2560}, {2560, 2048}, {512, 2560}, {256, 2560}, {2560, 256}, {4096, 2560},
            {2560, 4096}, {1024, 2560}, {10752, 2560}, {262144, 2560}}};
    for (auto const& shape : kShapes)
    {
        for (int32_t const m : {1, 12, 16, 24, 32, 4096, 12288})
        {
            EXPECT_NE(int4LiveTileSelect(table, shape[0], shape[1], 32, m), nullptr)
                << shape[0] << "x" << shape[1] << " M=" << m;
        }
    }
}

TEST(Int4LiveTilePolicyTest, UnmeasuredDevicesHaveNoTable)
{
    for (int32_t const sm : {0, 80, 86, 89, 100, 110, 121})
    {
        for (int32_t const smCount : {8, 16})
        {
            Int4LiveTileDevice const device{sm, smCount, 16 * kGiB};
            EXPECT_EQ(int4LiveTileTable(device).count, 0u) << sm;
            EXPECT_EQ(int4LiveTileSelect(int4LiveTileTable(device), 10240, 2560, 32, 12), nullptr) << sm;
        }
    }
}

TEST(Int4LiveTilePolicyTest, OrinNx16SelectsItsOwnTable)
{
    Int4LiveTileTable const nx = int4LiveTileTable(kOrinNx16);
    Int4LiveTileTable const agx = int4LiveTileTable(kAgxOrin32);
    EXPECT_NE(nx.rows, agx.rows);
    EXPECT_EQ(int4LiveTileTable(Int4LiveTileDevice{87, 8, kInt4LiveTileOrinNx16MinMemoryBytes}).rows, nx.rows);
}

TEST(Int4LiveTilePolicyTest, OtherSm87DevicesKeepTheDefaultTable)
{
    Int4LiveTileTable const agx = int4LiveTileTable(kAgxOrin32);
    EXPECT_EQ(int4LiveTileTable(kAgxOrin64).rows, agx.rows);
    // 8-SM modules with 8 GB or less, and other SM counts.
    for (Int4LiveTileDevice const device : {Int4LiveTileDevice{87, 8, 8 * kGiB},
             Int4LiveTileDevice{87, 8, kInt4LiveTileOrinNx16MinMemoryBytes - 1}, Int4LiveTileDevice{87, 4, 4 * kGiB},
             Int4LiveTileDevice{87, 14, 32 * kGiB}, Int4LiveTileDevice{87, 16, 16 * kGiB}})
    {
        EXPECT_EQ(int4LiveTileTable(device).rows, agx.rows) << device.smCount << " SMs, " << device.memoryBytes;
    }
}

TEST(Int4LiveTilePolicyTest, Sm87TablesAreWellFormed)
{
    {
        SCOPED_TRACE("AGX Orin table");
        expectWellFormed(int4LiveTileTable(kAgxOrin32));
    }
    {
        SCOPED_TRACE("Orin NX 16 GB table");
        expectWellFormed(int4LiveTileTable(kOrinNx16));
    }
}

TEST(Int4LiveTilePolicyTest, Sm87TablesCoverGemma4E4BGroup32Decoder)
{
    {
        SCOPED_TRACE("AGX Orin table");
        expectCoversGemma4E4BGroup32Decoder(int4LiveTileTable(kAgxOrin32));
    }
    {
        SCOPED_TRACE("Orin NX 16 GB table");
        expectCoversGemma4E4BGroup32Decoder(int4LiveTileTable(kOrinNx16));
    }
}

// A layer gets the live-tile tactic at build time when the build device's table lists its shape, and looks the
// variant up in the run device's table; equal shape sets keep every such layer on a measured row.
TEST(Int4LiveTilePolicyTest, Sm87TablesListTheSameShapes)
{
    EXPECT_EQ(shapesOf(int4LiveTileTable(kOrinNx16)), shapesOf(int4LiveTileTable(kAgxOrin32)));
}

TEST(Int4LiveTilePolicyTest, UnmeasuredRuleFitsTheRowsWithoutSplitK)
{
    for (int32_t const m : {1, 12, 16, 17, 32, 33, 64, 65, 128, 129, 8192})
    {
        Int4GemmTile const tile = int4LiveTileUnmeasured(m);
        EXPECT_TRUE(isCompiled(tile)) << m;
        EXPECT_EQ(tile.splitK, 1) << m;
        EXPECT_TRUE(tile.bM >= m || tile.bM == 128) << m;
        if (m > 16)
        {
            EXPECT_LT(tile.bM / 2, m) << m;
        }
    }
}

TEST(Int4LiveTilePolicyTest, PinsParseShapesAndWildcard)
{
    auto const pins = int4ParseTilePins("10240:2560=8,*=2,2560:10240=7");
    ASSERT_EQ(pins.size(), 3u);
    EXPECT_EQ(int4PinnedTactic(pins, 10240, 2560), 8);
    EXPECT_EQ(int4PinnedTactic(pins, 2560, 10240), 7);
    EXPECT_EQ(int4PinnedTactic(pins, 512, 2560), 2);
    EXPECT_EQ(int4PinnedTactic(int4ParseTilePins("10240:2560=8"), 512, 2560), 0);
}

TEST(Int4LiveTilePolicyTest, MalformedPinsAreDropped)
{
    EXPECT_TRUE(int4ParseTilePins(nullptr).empty());
    EXPECT_TRUE(int4ParseTilePins("").empty());
    for (char const* const spec : {"10240:2560", "=8", "10240=8", "10240:2560=0", "10240:2560=1000", "10240:2560=8x",
             "a:b=3", "10240:=3", "*=", "-4:2560=3"})
    {
        EXPECT_TRUE(int4ParseTilePins(spec).empty()) << spec;
    }
    auto const pins = int4ParseTilePins("bad,10240:2560=8,,*=x");
    ASSERT_EQ(pins.size(), 1u);
    EXPECT_EQ(pins[0].tactic, 8);
}

} // namespace
} // namespace trt_edgellm::plugins
