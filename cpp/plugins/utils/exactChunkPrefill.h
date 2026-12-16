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

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

//! Operations of edgellmExactChunkPrefill.
enum EdgellmExactChunkOp : int32_t
{
    //! Arm the next prefill on the calling thread: one chunk of prefix @p prefixId of @p owner, @p prefixRows rows in
    //! all, starting at row @p start. Returns 0, or -1 for invalid arguments.
    kEdgellmExactChunkBegin = 1,
    //! Disarm the calling thread after the prefill was enqueued. Returns 0.
    kEdgellmExactChunkEnd = 2,
    //! Free the FP16 history of @p owner. Returns 0.
    kEdgellmExactChunkRelease = 3,
    //! Returns the bytes of FP16 history held by @p owner, or by all owners when @p owner is 0.
    kEdgellmExactChunkBytes = 4,
    //! Returns how many layer launches read the KV cache instead of the history since the process started.
    kEdgellmExactChunkFallbacks = 5,
    //! Returns the row count row-count-dependent kernels on the calling thread size themselves for, else 0.
    kEdgellmExactChunkRowsHint = 6,
    //! Free the FP16 history of @p owner with cudaFree, for an owner whose streams may be gone. Returns 0.
    kEdgellmExactChunkReleaseAtTeardown = 7,
};

//! The plugin library exports `extern "C" int64_t edgellmExactChunkPrefill(int32_t op, uint64_t owner, uint64_t
//! prefixId, int64_t prefixRows, int32_t start)`, the host entry point of trt_edgellm::plugins::ExactChunkPrefill;
//! @p op is an EdgellmExactChunkOp, and arguments an operation does not use are ignored.

namespace trt_edgellm
{
namespace plugins
{

//! Exact chunked prefill: a prefix computed over several prefills ends up with the same KV cache, bit for bit, as one
//! prefill of the whole prefix.
//!
//! One prefill attends over FP16 K/V of all its rows, and its INT4 GEMM and LoRA kernels choose their configuration
//! for its row count. A later prefill of the same prefix reads earlier rows back from the KV cache (FP8 values when the
//! cache is FP8) and runs its kernels for fewer rows, which changes the summation order of split-K variants. While
//! armed, every layer that owns a KV cache also keeps its FP16 K/V rows in a side buffer keyed by its cache, and
//! attention of a later chunk reads earlier rows from there; row-count-dependent kernels size themselves for the whole
//! prefix (rowsHint).
//!
//! History belongs to an owner (a runtime), and arming applies to the thread that enqueues the prefill, so runtimes
//! in one process do not see each other's state. An owner arms around one batch-1 prefill; its history persists across
//! chunks of the same prefix id and is discarded when another id begins. Release and begin of an owner must not
//! overlap that owner's prefills. A layer whose history does not reach the chunk's start falls back to the cache and
//! counts a fallback; the result is then correct but not bit-identical.
class ExactChunkPrefill
{
public:
    struct History
    {
        half* k{nullptr};
        half* v{nullptr};
        int64_t capacityRows{0};
        int64_t rowElems{0};
        //! Rows [0, filledRows) hold this prefix's FP16 K/V.
        int64_t filledRows{0};
    };

    static ExactChunkPrefill& instance() noexcept;

    int32_t begin(uint64_t owner, uint64_t prefixId, int64_t prefixRows, int32_t start) noexcept;
    void end() noexcept;
    //! Frees with cudaFreeAsync on the streams that allocated the history, or with cudaFree when @p atTeardown.
    void release(uint64_t owner, bool atTeardown = false) noexcept;
    int64_t bytes(uint64_t owner) const noexcept;
    int64_t fallbacks() const noexcept;

    //! Whole-prefix row count while the calling thread is armed, else 0.
    int64_t rowsHint() const noexcept;
    //! First row of the calling thread's armed chunk.
    int32_t start() const noexcept;

    //! History of the layer owning KV cache @p cache, created (allocated on @p stream) when @p create; nullptr when
    //! the calling thread is not armed, or the history is not created or not allocatable. Valid until the owner's next
    //! begin() of another prefix or its release().
    History* history(void const* cache, int64_t rowElems, bool create, cudaStream_t stream) noexcept;

    //! True when @p history holds every row before the armed chunk and room for @p rows more; counts a fallback when
    //! the calling thread is armed and it does not.
    bool covers(History const* history, int64_t rows, char const* layerKind) noexcept;

private:
    struct Entry
    {
        void const* cache{nullptr};
        History history;
        cudaStream_t stream{nullptr};
    };

    struct Session
    {
        uint64_t prefixId{0};
        int64_t prefixRows{0};
        int32_t start{0};
        int64_t bytes{0};
        std::vector<std::unique_ptr<Entry>> entries;
    };

    static void freeEntries(Session& session, bool synchronous) noexcept;

    mutable std::mutex mMutex;
    std::unordered_map<uint64_t, std::unique_ptr<Session>> mSessions;
    int64_t mFallbacks{0};
};

} // namespace plugins
} // namespace trt_edgellm
