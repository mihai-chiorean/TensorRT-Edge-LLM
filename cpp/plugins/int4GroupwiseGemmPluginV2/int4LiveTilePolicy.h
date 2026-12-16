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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace trt_edgellm::plugins
{

//! CTA tile of one INT4 W4A16 GEMM variant. bN = 128 and bK = 64 are fixed.
struct Int4GemmTile
{
    int32_t bM;
    int32_t stages;
    int32_t splitK;
};

constexpr bool operator==(Int4GemmTile const& a, Int4GemmTile const& b) noexcept
{
    return a.bM == b.bM && a.stages == b.stages && a.splitK == b.splitK;
}

//! Tactic id Int4GroupwiseGemmPluginV2 reports for a layer whose variant follows
//! the live row count. Ids 1..N name one compiled variant each (table index + 1).
inline constexpr int32_t kInt4LiveTileTactic{1000};

//! maxM of the last row of a shape: it serves every larger M.
inline constexpr int32_t kInt4LiveTileOpenEnded{std::numeric_limits<int32_t>::max()};

//! One measured choice: for a (N, K, group size) problem, `tile` is the fastest
//! compiled variant for row counts up to maxM and above the previous row's maxM.
struct Int4LiveTileRow
{
    int32_t n;
    int32_t k;
    int32_t groupSize;
    int32_t maxM;
    Int4GemmTile tile;
};

struct Int4LiveTileTable
{
    Int4LiveTileRow const* rows{nullptr};
    size_t count{0};
};

namespace detail
{
// Rows of one shape are contiguous, ascending in maxM, and end with kInt4LiveTileOpenEnded.
inline constexpr Int4LiveTileRow kInt4LiveTileSm87[] = {
#include "int4LiveTileTableSm87.inc"
};
inline constexpr Int4LiveTileRow kInt4LiveTileSm87OrinNx16[] = {
#include "int4LiveTileTableSm87OrinNx16.inc"
};
} // namespace detail

//! Properties of the GPU a plugin runs on that select its live-tile table.
struct Int4LiveTileDevice
{
    int32_t smVersion;   //!< Compute capability, major * 10 + minor.
    int32_t smCount;     //!< Multiprocessor count.
    int64_t memoryBytes; //!< Total device memory.
};

//! Orin NX 16 GB: SM87 with 8 multiprocessors and 16 GB. Other 8-SM Orin modules have 8 GB or less and were
//! not measured, so they keep the default SM87 table.
inline constexpr int32_t kInt4LiveTileOrinNxSmCount{8};
inline constexpr int64_t kInt4LiveTileOrinNx16MinMemoryBytes{int64_t{12} << 30};

constexpr bool int4IsOrinNx16(Int4LiveTileDevice const& device) noexcept
{
    return device.smVersion == 87 && device.smCount == kInt4LiveTileOrinNxSmCount
        && device.memoryBytes >= kInt4LiveTileOrinNx16MinMemoryBytes;
}

//! Measured table for a device; empty where nothing was measured, which leaves the
//! choice to TensorRT's build-time timing. The tables of one compute capability list
//! the same shapes, so an engine built on one device finds rows on another.
constexpr Int4LiveTileTable int4LiveTileTable(Int4LiveTileDevice const& device) noexcept
{
    if (device.smVersion != 87)
    {
        return {};
    }
    if (int4IsOrinNx16(device))
    {
        return {detail::kInt4LiveTileSm87OrinNx16,
            sizeof(detail::kInt4LiveTileSm87OrinNx16) / sizeof(detail::kInt4LiveTileSm87OrinNx16[0])};
    }
    return {detail::kInt4LiveTileSm87, sizeof(detail::kInt4LiveTileSm87) / sizeof(detail::kInt4LiveTileSm87[0])};
}

//! Rows that one group of M tiles covers on Orin NX 16 GB (see int4GemmMTileGroup).
inline constexpr int32_t kInt4GemmOrinNx16GroupRows{256};

//! Number of M tiles of bM rows whose thread blocks the GEMM kernels issue together, over all N tiles,
//! before they move to the next M tiles (the kernels' grouped-M rasterization width). 1 issues every M tile
//! of an N tile in turn, which reads the whole activation operand once per N tile; a group reads only its
//! own rows per N tile and the weights once per group. On Orin NX 16 GB the ungrouped order made the GEMMs
//! take up to about twice as long above about 350 rows, and groups of 256 rows measured fastest. A launch of no
//! more tiles than one group runs in the ungrouped order. The width only orders thread blocks, so the
//! output does not depend on it. Other devices were not measured and keep 1.
constexpr int32_t int4GemmMTileGroup(Int4LiveTileDevice const& device, int32_t bM) noexcept
{
    if (!int4IsOrinNx16(device) || bM <= 0)
    {
        return 1;
    }
    return std::max(int32_t{1}, kInt4GemmOrinNx16GroupRows / bM);
}

//! Tile for m rows of a (n, k, groupSize) problem, or nullptr when the table has
//! no row for the shape.
constexpr Int4GemmTile const* int4LiveTileSelect(
    Int4LiveTileTable table, int32_t n, int32_t k, int32_t groupSize, int32_t m) noexcept
{
    for (size_t i = 0; i < table.count; ++i)
    {
        Int4LiveTileRow const& row = table.rows[i];
        if (row.n == n && row.k == k && row.groupSize == groupSize && m <= row.maxM)
        {
            return &row.tile;
        }
    }
    return nullptr;
}

//! Tile for a live-tile layer whose shape has no measured row on this device:
//! the smallest tile that holds the rows, without split-K, so it serves every K.
constexpr Int4GemmTile int4LiveTileUnmeasured(int32_t m) noexcept
{
    if (m <= 16)
    {
        return {16, 4, 1};
    }
    if (m <= 32)
    {
        return {32, 4, 1};
    }
    if (m <= 64)
    {
        return {64, 3, 1};
    }
    return {128, 4, 1};
}

//! One entry of EDGELLM_INT4_GEMM_PIN: a 1-based variant id for a (n, k) shape,
//! or for every shape when n and k are 0.
struct Int4TilePin
{
    int32_t n;
    int32_t k;
    int32_t tactic;
};

//! Parse "N:K=tactic[,N:K=tactic...]"; "*=tactic" pins every shape. Malformed
//! entries are dropped.
inline std::vector<Int4TilePin> int4ParseTilePins(char const* spec)
{
    std::vector<Int4TilePin> pins;
    if (spec == nullptr)
    {
        return pins;
    }
    std::string const text(spec);
    size_t begin = 0;
    while (begin <= text.size())
    {
        size_t const end = std::min(text.find(',', begin), text.size());
        std::string const entry = text.substr(begin, end - begin);
        begin = end + 1;
        size_t const eq = entry.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= entry.size())
        {
            continue;
        }
        std::string const shape = entry.substr(0, eq);
        char* tail{nullptr};
        long const tactic = std::strtol(entry.c_str() + eq + 1, &tail, 10);
        if (*tail != '\0' || tactic < 1 || tactic >= kInt4LiveTileTactic)
        {
            continue;
        }
        if (shape == "*")
        {
            pins.push_back({0, 0, static_cast<int32_t>(tactic)});
            continue;
        }
        char* kText{nullptr};
        long const n = std::strtol(shape.c_str(), &kText, 10);
        if (*kText != ':')
        {
            continue;
        }
        long const k = std::strtol(kText + 1, &tail, 10);
        if (*tail != '\0' || n < 1 || k < 1 || n > std::numeric_limits<int32_t>::max()
            || k > std::numeric_limits<int32_t>::max())
        {
            continue;
        }
        pins.push_back({static_cast<int32_t>(n), static_cast<int32_t>(k), static_cast<int32_t>(tactic)});
    }
    return pins;
}

//! Pinned 1-based variant id for a shape, or 0. An exact shape wins over "*".
inline int32_t int4PinnedTactic(std::vector<Int4TilePin> const& pins, int32_t n, int32_t k) noexcept
{
    int32_t wildcard{0};
    for (Int4TilePin const& pin : pins)
    {
        if (pin.n == n && pin.k == k)
        {
            return pin.tactic;
        }
        if (pin.n == 0 && pin.k == 0)
        {
            wildcard = pin.tactic;
        }
    }
    return wildcard;
}

} // namespace trt_edgellm::plugins
