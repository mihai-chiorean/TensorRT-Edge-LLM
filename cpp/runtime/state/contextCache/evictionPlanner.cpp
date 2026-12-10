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

#include "runtime/state/contextCache/evictionPlanner.h"

#include "common/checkMacros.h"
#include "runtime/state/contextCache/blockTree.h"
#include "runtime/state/contextCache/cacheRecord.h"
#include "runtime/state/contextCache/resourcePools.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace trt_edgellm
{
namespace rt
{
namespace
{

constexpr std::array<ResourceType, 5> kRESOURCE_TYPES{ResourceType::kBaseKvPage, ResourceType::kDraftKvPage,
    ResourceType::kRecurrentSnapshot, ResourceType::kPartialKvSnapshot, ResourceType::kSwaKvPage};

} // namespace

TreeEvictionPlan EvictionPlanner::planWithTree(ResourceDemand const& demand, ResourcePools const& pools,
    BlockTree const& tree, CacheRecordStore const& records, std::vector<PageId> const& excludePages,
    std::optional<RecordId> mruRecord)
{
    ELLM_CHECK(demand.isNonNegative(), "Context cache eviction demand must be non-negative");

    int32_t const baseDeficit = std::max(0, demand.baseKvPages - pools.freeCount(ResourceType::kBaseKvPage));
    std::vector<PageId> shedLeaves;
    if (baseDeficit > 0)
    {
        shedLeaves = tree.evictableLeaves(excludePages);
        if (shedLeaves.size() > static_cast<size_t>(baseDeficit))
        {
            shedLeaves.resize(static_cast<size_t>(baseDeficit));
        }
    }
    std::unordered_set<PageId> const shedPages(shedLeaves.begin(), shedLeaves.end());

    TreeEvictionPlan result;
    result.basePagesToEvict = static_cast<int32_t>(shedLeaves.size());

    auto const satisfied = [&]() {
        for (ResourceType const type : kRESOURCE_TYPES)
        {
            int64_t available
                = static_cast<int64_t>(pools.freeCount(type)) + static_cast<int64_t>(result.nonBaseReclaimed.get(type));
            if (type == ResourceType::kBaseKvPage)
            {
                available += static_cast<int64_t>(result.basePagesToEvict);
            }
            if (available < static_cast<int64_t>(demand.get(type)))
            {
                return false;
            }
        }
        return true;
    };
    if (satisfied())
    {
        result.feasible = true;
        return result;
    }

    std::unordered_map<ResourceId, int32_t> simulatedCacheRefs;
    auto const releaseRecord = [&](RecordId recordId) {
        for (ResourceId const& resource : records.get(recordId).resources())
        {
            // A shed leaf is already counted in basePagesToEvict and leaves the tree before any record is evicted.
            if (resource.type == ResourceType::kBaseKvPage && shedPages.count(resource.index) > 0)
            {
                continue;
            }
            auto simulatedRef = simulatedCacheRefs.find(resource);
            if (simulatedRef == simulatedCacheRefs.end())
            {
                // Base pages are owned per-record by the tree node cacheRef; the pool only carries a 0/1
                // reservation. Seed the simulation from the authoritative per-record count so a prefix shared
                // by N records is not mistaken for a single owner.
                int32_t const startRef = (resource.type == ResourceType::kBaseKvPage)
                    ? tree.cacheRefCount(resource.index)
                    : pools.cacheRefCount(resource);
                simulatedRef = simulatedCacheRefs.emplace(resource, startRef).first;
            }
            ELLM_CHECK(
                simulatedRef->second > 0, "Context cache eviction record releases a resource with no cache reference");
            --simulatedRef->second;
            if (simulatedRef->second == 0 && pools.activeRefCount(resource) == 0)
            {
                ++result.nonBaseReclaimed.get(resource.type);
            }
        }
    };

    std::vector<RecordId> evictionOrder = records.lruToMru();
    if (mruRecord.has_value())
    {
        auto const hit = std::find(evictionOrder.begin(), evictionOrder.end(), *mruRecord);
        ELLM_CHECK(hit != evictionOrder.end(), "Context cache MRU override record does not exist");
        evictionOrder.erase(hit);
        evictionOrder.push_back(*mruRecord);
    }

    // The commit dissolves every record that owned a shed leaf, apart from mruRecord, whatever its recency. Their
    // releases are certain, so they count before any further record is chosen as a victim.
    std::unordered_set<RecordId> dissolvedRecords;
    if (!shedPages.empty())
    {
        for (RecordId const recordId : evictionOrder)
        {
            if (mruRecord.has_value() && recordId == *mruRecord)
            {
                continue;
            }
            std::vector<PageId> const& path = records.get(recordId).basePagePath;
            if (std::any_of(path.begin(), path.end(), [&](PageId page) { return shedPages.count(page) > 0; }))
            {
                dissolvedRecords.insert(recordId);
                releaseRecord(recordId);
            }
        }
        if (satisfied())
        {
            result.feasible = true;
            return result;
        }
    }

    for (RecordId const recordId : evictionOrder)
    {
        if (dissolvedRecords.count(recordId) > 0)
        {
            continue;
        }
        result.recordVictims.push_back(recordId);
        releaseRecord(recordId);
        if (satisfied())
        {
            result.feasible = true;
            return result;
        }
    }
    return TreeEvictionPlan{};
}

} // namespace rt
} // namespace trt_edgellm
