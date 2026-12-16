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

#include "runtime/state/contextCache/contextCacheTypes.h"

#include <optional>
#include <vector>

namespace trt_edgellm
{
namespace rt
{

class BlockTree;
class CacheRecordStore;
class ResourcePools;

//! Hybrid eviction plan: base pages are reclaimed individually from tree leaves; non-base resources are reclaimed
//! via record eviction.
struct TreeEvictionPlan
{
    bool feasible{};
    //! Tree leaves to remove, in eviction order. The commit dissolves the records that end on them.
    std::vector<PageId> shedLeaves;
    std::vector<RecordId> recordVictims;
    ResourceDemand nonBaseReclaimed;
};

//! Simulates eviction across all typed resource pools without mutating them.
//!
//! Planning is read-only. Records are walked from LRU to MRU, pinned records after all unpinned ones, simulating each
//! cache-reference release and counting a resource as reclaimed only when its simulated cache count and real active
//! count both reach zero. While base pages are short, a walked record that ends on an evictable tree leaf sheds that
//! leaf, counted once as a tree page, and the commit dissolves the record; every other walked record is listed in
//! recordVictims. This preserves shared ancestors and returns the shortest prefix of the recency order that satisfies
//! the complete multi-pool demand.
class EvictionPlanner
{
public:
    //! Hybrid planner: base pages evicted from tree leaves, non-base resources evicted via records. mruRecord, when
    //! present, is visited after every other record of its pinning tier so a newly confirmed hit affects this
    //! simulation without mutating real recency state before acquisition succeeds.
    static TreeEvictionPlan planWithTree(ResourceDemand const& demand, ResourcePools const& pools,
        BlockTree const& tree, CacheRecordStore const& records, std::vector<PageId> const& excludePages,
        std::optional<RecordId> mruRecord = std::nullopt);
};

} // namespace rt
} // namespace trt_edgellm
