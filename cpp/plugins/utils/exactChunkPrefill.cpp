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

#include "exactChunkPrefill.h"
#include "pluginUtils.h"

#include "common/logger.h"

namespace trt_edgellm
{
namespace plugins
{
namespace
{
constexpr int64_t kCapacityAlignRows{128};

//! The session armed on this thread; it stays alive while armed because its owner neither releases nor begins
//! another prefix while one of its prefills is being enqueued.
thread_local void* tArmed{nullptr};
} // namespace

ExactChunkPrefill& ExactChunkPrefill::instance() noexcept
{
    static ExactChunkPrefill sInstance;
    return sInstance;
}

int32_t ExactChunkPrefill::begin(uint64_t owner, uint64_t prefixId, int64_t prefixRows, int32_t start) noexcept
{
    if (owner == 0 || prefixRows <= 0 || start < 0 || start >= prefixRows)
    {
        return -1;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    std::unique_ptr<Session>& slot = mSessions[owner];
    if (slot == nullptr)
    {
        slot = std::make_unique<Session>();
    }
    Session& session = *slot;
    if (prefixId != session.prefixId)
    {
        for (auto& entry : session.entries)
        {
            entry->history.filledRows = 0;
        }
        session.prefixId = prefixId;
    }
    if (!session.entries.empty() && session.entries.front()->history.capacityRows < prefixRows)
    {
        freeEntries(session, false);
    }
    session.prefixRows = prefixRows;
    session.start = start;
    tArmed = &session;
    return 0;
}

void ExactChunkPrefill::end() noexcept
{
    tArmed = nullptr;
}

void ExactChunkPrefill::release(uint64_t owner, bool atTeardown) noexcept
{
    std::unique_ptr<Session> session;
    {
        std::lock_guard<std::mutex> lock(mMutex);
        auto const it = mSessions.find(owner);
        if (it == mSessions.end())
        {
            return;
        }
        session = std::move(it->second);
        mSessions.erase(it);
    }
    if (tArmed == session.get())
    {
        tArmed = nullptr;
    }
    freeEntries(*session, atTeardown);
}

void ExactChunkPrefill::freeEntries(Session& session, bool synchronous) noexcept
{
    if (session.bytes > 0)
    {
        LOG_INFO("Exact chunked prefill: freed %lld bytes of FP16 history (%zu layers)",
            static_cast<long long>(session.bytes), session.entries.size());
    }
    for (auto& entry : session.entries)
    {
        if (synchronous)
        {
            cudaFree(entry->history.k);
            cudaFree(entry->history.v);
            continue;
        }
        // The owner releases only after the prefills that used the history were enqueued on these streams.
        cudaFreeAsync(entry->history.k, entry->stream);
        cudaFreeAsync(entry->history.v, entry->stream);
    }
    session.entries.clear();
    session.bytes = 0;
}

int64_t ExactChunkPrefill::bytes(uint64_t owner) const noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    int64_t total{0};
    for (auto const& [key, session] : mSessions)
    {
        if (owner == 0 || key == owner)
        {
            total += session->bytes;
        }
    }
    return total;
}

int64_t ExactChunkPrefill::fallbacks() const noexcept
{
    std::lock_guard<std::mutex> lock(mMutex);
    return mFallbacks;
}

int64_t ExactChunkPrefill::rowsHint() const noexcept
{
    auto const* session = static_cast<Session const*>(tArmed);
    return session != nullptr ? session->prefixRows : 0;
}

int32_t ExactChunkPrefill::start() const noexcept
{
    auto const* session = static_cast<Session const*>(tArmed);
    return session != nullptr ? session->start : 0;
}

ExactChunkPrefill::History* ExactChunkPrefill::history(
    void const* cache, int64_t rowElems, bool create, cudaStream_t stream) noexcept
{
    auto* session = static_cast<Session*>(tArmed);
    if (session == nullptr)
    {
        return nullptr;
    }
    for (auto& entry : session->entries)
    {
        if (entry->cache == cache)
        {
            return entry->history.rowElems == rowElems ? &entry->history : nullptr;
        }
    }
    if (!create)
    {
        return nullptr;
    }
    auto entry = std::make_unique<Entry>();
    entry->cache = cache;
    entry->stream = stream;
    entry->history.rowElems = rowElems;
    entry->history.capacityRows
        = (session->prefixRows + kCapacityAlignRows - 1) / kCapacityAlignRows * kCapacityAlignRows;
    size_t const bytes = static_cast<size_t>(entry->history.capacityRows * rowElems) * sizeof(half);
    if (cudaMallocAsync(reinterpret_cast<void**>(&entry->history.k), bytes, stream) != cudaSuccess
        || cudaMallocAsync(reinterpret_cast<void**>(&entry->history.v), bytes, stream) != cudaSuccess)
    {
        cudaGetLastError();
        cudaFreeAsync(entry->history.k, stream);
        LOG_WARNING(
            "Exact chunked prefill: no memory for %zu bytes of FP16 history; the layer reads the KV cache", 2 * bytes);
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    session->bytes += static_cast<int64_t>(2 * bytes);
    session->entries.push_back(std::move(entry));
    return &session->entries.back()->history;
}

bool ExactChunkPrefill::covers(History const* history, int64_t rows, char const* layerKind) noexcept
{
    auto const* session = static_cast<Session const*>(tArmed);
    if (session == nullptr)
    {
        return false;
    }
    if (history != nullptr && history->filledRows >= session->start && session->start + rows <= history->capacityRows)
    {
        return true;
    }
    std::lock_guard<std::mutex> lock(mMutex);
    if (mFallbacks++ == 0)
    {
        LOG_WARNING(
            "Exact chunked prefill: a %s layer reads the KV cache (chunk start %d, history %lld rows); "
            "this prefix may differ from one computed in one prefill",
            layerKind, session->start, history != nullptr ? static_cast<long long>(history->filledRows) : 0LL);
    }
    return false;
}

} // namespace plugins
} // namespace trt_edgellm

extern "C" EDGELLM_PLUGIN_EXPORT int64_t edgellmExactChunkPrefill(
    int32_t op, uint64_t owner, uint64_t prefixId, int64_t prefixRows, int32_t start) noexcept
{
    auto& exact = trt_edgellm::plugins::ExactChunkPrefill::instance();
    switch (op)
    {
    case kEdgellmExactChunkBegin: return exact.begin(owner, prefixId, prefixRows, start);
    case kEdgellmExactChunkEnd: exact.end(); return 0;
    case kEdgellmExactChunkRelease: exact.release(owner); return 0;
    case kEdgellmExactChunkBytes: return exact.bytes(owner);
    case kEdgellmExactChunkFallbacks: return exact.fallbacks();
    case kEdgellmExactChunkRowsHint: return exact.rowsHint();
    case kEdgellmExactChunkReleaseAtTeardown: exact.release(owner, true); return 0;
    default: return -1;
    }
}
