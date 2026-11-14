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

#include "runtime/exec/mapBindingCache.h"

#include "common/logger.h"
#include "common/trtInterop.h"
#include "common/trtUtils.h"

namespace trt_edgellm
{
namespace rt
{

void MapBindingCache::initialize(
    std::vector<char const*> const& names, std::vector<bool> const& isInputFlags, std::vector<bool> const& isMapBound)
{
    mMapBindings.clear();
    mMapBindingIndex.assign(names.size(), -1);
    for (size_t i = 0; i < names.size(); ++i)
    {
        if (!isMapBound[i])
        {
            continue;
        }
        mMapBindingIndex[i] = static_cast<int32_t>(mMapBindings.size());
        mMapBindings.push_back(MapBinding{names[i], isInputFlags[i]});
    }
}

void MapBindingCache::invalidateAll()
{
    for (auto& binding : mMapBindings)
    {
        binding.valid = false;
    }
    mResolvedMap = nullptr;
}

bool MapBindingCache::apply(TensorMap const& map, BindingTarget& target)
{
    mLastFailedBinding = nullptr;
    mLastApplyChanged = false;
    // Name lookups are resolved once per TensorMap generation; every step still compares each
    // tensor's current address and shape, because tensors are reshaped without a map change.
    bool const resolve = mResolvedMap != &map || mResolvedGeneration != map.generation();
    if (resolve)
    {
        mResolvedMap = nullptr; // set again only after every binding resolved and applied
    }
    for (auto& binding : mMapBindings)
    {
        char const* name = binding.name;
        if (resolve)
        {
            binding.tensor = map.get(name);
        }
        Tensor* tensor = binding.tensor;
        if (tensor == nullptr)
        {
            mResolvedMap = nullptr;
            mLastFailedBinding = name;
            return false;
        }
        auto const address = reinterpret_cast<uintptr_t>(tensor->rawPointer());
        nvinfer1::Dims const dims = toTrtDims(*tensor);
        if (binding.valid && binding.address == address && dimsEqual(binding.dims, dims))
        {
            continue;
        }
        binding.valid = false;
        mLastApplyChanged = true;
        if (!target.setTensorAddress(name, tensor->rawPointer()))
        {
            mLastFailedBinding = name;
            return false;
        }
        if (binding.isInput && !target.setInputShape(name, dims))
        {
            mLastFailedBinding = name;
            return false;
        }
        binding.address = address;
        binding.dims = binding.isInput ? dims : target.getTensorShape(name);
        binding.valid = true;
    }
    mResolvedMap = &map;
    mResolvedGeneration = map.generation();
    return true;
}

std::optional<std::pair<uintptr_t, nvinfer1::Dims>> MapBindingCache::cached(int32_t ioIndex) const
{
    size_t const index = static_cast<size_t>(ioIndex);
    if (index >= mMapBindingIndex.size())
    {
        return std::nullopt;
    }
    int32_t const mapIndex = mMapBindingIndex[index];
    if (mapIndex < 0 || !mMapBindings[static_cast<size_t>(mapIndex)].valid)
    {
        return std::nullopt;
    }
    auto const& binding = mMapBindings[static_cast<size_t>(mapIndex)];
    return std::make_pair(binding.address, binding.dims);
}

bool bindRegistryCached(TensorRegistry const& registry, BindingTarget& target, TensorMap const& tensorMap,
    InferenceDims const& inferenceDims, RegistryBindingCache& cache, bool& changed)
{
    changed = false;
    auto const& specs = registry.allExpandedSpecs();
    if (cache.entries.size() != specs.size())
    {
        cache.entries.assign(specs.size(), RegistryBindingCache::Entry{});
        cache.map = nullptr;
    }
    bool const resolve = cache.map != &tensorMap || cache.generation != tensorMap.generation();
    bool success = true;
    for (size_t i = 0; i < specs.size(); ++i)
    {
        auto const& spec = specs[i];
        auto& entry = cache.entries[i];
        if (resolve)
        {
            entry.tensor = tensorMap.get(spec.name);
        }
        Tensor* tensor = entry.tensor;
        if (!tensor)
        {
            LOG_ERROR("tensor '%s' not in tensorMap", spec.name.c_str());
            entry.valid = false;
            success = false;
            continue;
        }
        auto const address = reinterpret_cast<uintptr_t>(tensor->rawPointer());
        nvinfer1::Dims dims{};
        if (spec.io == TensorIO::kInput)
        {
            // KV cache and similar tensors are allocated at maxBatchSize but bound at the step's shape.
            dims = toTrtDims(registry.resolveShape(spec.shape, inferenceDims));
        }
        if (entry.valid && entry.address == address && (spec.io != TensorIO::kInput || dimsEqual(entry.dims, dims)))
        {
            continue;
        }
        entry.valid = false;
        changed = true;
        if (!target.setTensorAddress(spec.name.c_str(), tensor->rawPointer()))
        {
            LOG_ERROR("setTensorAddress failed for '%s'", spec.name.c_str());
            success = false;
            continue;
        }
        if (spec.io == TensorIO::kInput && !target.setInputShape(spec.name.c_str(), dims))
        {
            LOG_ERROR("setInputShape failed for '%s'", spec.name.c_str());
            success = false;
            continue;
        }
        entry.address = address;
        entry.dims = dims;
        entry.valid = true;
    }
    cache.map = success ? &tensorMap : nullptr;
    cache.generation = tensorMap.generation();
    return success;
}

} // namespace rt
} // namespace trt_edgellm
