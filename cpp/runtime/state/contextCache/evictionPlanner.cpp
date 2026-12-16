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

    TreeEvictionPlan result;
    std::unordered_set<PageId> shedPages;
    auto const available = [&](ResourceType type) {
        int64_t count
            = static_cast<int64_t>(pools.freeCount(type)) + static_cast<int64_t>(result.nonBaseReclaimed.get(type));
        if (type == ResourceType::kBaseKvPage)
        {
            count += static_cast<int64_t>(result.shedLeaves.size());
        }
        return count;
    };
    auto const satisfied = [&]() {
        return std::all_of(kRESOURCE_TYPES.begin(), kRESOURCE_TYPES.end(),
            [&](ResourceType type) { return available(type) >= static_cast<int64_t>(demand.get(type)); });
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
            // A shed leaf is counted as a tree page and leaves the tree before any record is evicted.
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

    std::vector<RecordId> evictionOrder = records.evictionOrder();
    if (mruRecord.has_value())
    {
        auto const hit = std::find(evictionOrder.begin(), evictionOrder.end(), *mruRecord);
        ELLM_CHECK(hit != evictionOrder.end(), "Context cache MRU override record does not exist");
        evictionOrder.erase(hit);
        // The hit moves to the end of its own tier: an unpinned hit still goes before every pinned record.
        auto const tierEnd = records.isPinned(*mruRecord) ? evictionOrder.end()
                                                          : std::find_if(evictionOrder.begin(), evictionOrder.end(),
                                                                [&](RecordId id) { return records.isPinned(id); });
        evictionOrder.insert(tierEnd, *mruRecord);
    }

    auto const baseShort
        = [&]() { return available(ResourceType::kBaseKvPage) < static_cast<int64_t>(demand.baseKvPages); };
    std::vector<PageId> const leaves = baseShort() ? tree.evictableLeaves(excludePages) : std::vector<PageId>{};
    std::unordered_set<PageId> const evictableLeaves(leaves.begin(), leaves.end());

    // One walk in record recency order. While base pages are short, a record that ends on an evictable leaf gives
    // up that leaf as a tree page and the commit dissolves the record; any other record is a victim.
    for (RecordId const recordId : evictionOrder)
    {
        std::vector<PageId> const& path = records.get(recordId).basePagePath;
        bool const protectedHit = mruRecord.has_value() && recordId == *mruRecord;
        if (!protectedHit && !path.empty() && baseShort() && evictableLeaves.count(path.back()) > 0
            && simulatedCacheRefs.count(ResourceId{ResourceType::kBaseKvPage, path.back()}) == 0)
        {
            result.shedLeaves.push_back(path.back());
            shedPages.insert(path.back());
        }
        else
        {
            result.recordVictims.push_back(recordId);
        }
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
