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

/*
 * Int4GroupwiseGemmPluginV2 with the live-tile tactic, at the plugin boundary:
 * which tactics a build is offered, that engines built with a timed tactic keep
 * loading, and that enqueue matches an FP32 host reference at the row counts
 * where the live-tile table of the test device changes variant. Also, how an
 * engine with an output width the GEMM cannot serve is restored and enqueued.
 */

#ifdef CUTE_DSL_INT4_FP16_GEMM_ENABLED

#include "common/dynamicLibrary.h"
#include "kernels/weightsTransform/int4/groupwiseGemm/v2/int4CuteDslRepack.h"
#include "platformCompat.h"
#include "plugins/int4GroupwiseGemmPluginV2/int4LiveTilePolicy.h"
#include "plugins/utils/exactChunkPrefill.h"
#include "testPluginLoader.h"

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace trt_edgellm::plugins
{
namespace
{
using namespace nvinfer1;

constexpr char const* kName{"Int4GroupwiseGemmPluginV2"};
constexpr char const* kLiveTileEnv{"EDGELLM_INT4_LIVE_TILE"};
constexpr int32_t kNumVariants{16};
// Largest M the enqueue test runs; bounds the activation and output buffers.
constexpr int32_t kMaxTestM{512};
constexpr int32_t kReferenceColumns{24};

#ifdef CUTE_DSL_INT4_FP16_GEMM_G32_ENABLED
constexpr bool kHasGroup32{true};
#else
constexpr bool kHasGroup32{false};
#endif

int32_t divUp(int32_t a, int32_t b)
{
    return (a + b - 1) / b;
}

Int4LiveTileDevice testDevice()
{
    int32_t major{}, minor{}, smCount{};
    size_t freeBytes{}, totalBytes{};
    EXPECT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    EXPECT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
    EXPECT_EQ(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    EXPECT_EQ(cudaMemGetInfo(&freeBytes, &totalBytes), cudaSuccess);
    return {major * 10 + minor, smCount, static_cast<int64_t>(totalBytes)};
}

std::unique_ptr<IPluginV3> createPlugin(int32_t n, int32_t k, int32_t groupSize, int64_t maxLockWorkspaceBytes = 0)
{
    auto* creator = static_cast<IPluginCreatorV3One*>(getPluginRegistry()->getCreator(kName, "1", ""));
    if (creator == nullptr)
    {
        return nullptr;
    }
    std::array<PluginField, 4> const fields{PluginField("gemm_n", &n, PluginFieldType::kINT32, 1),
        PluginField("gemm_k", &k, PluginFieldType::kINT32, 1),
        PluginField("group_size", &groupSize, PluginFieldType::kINT32, 1),
        PluginField("max_lock_workspace_bytes", &maxLockWorkspaceBytes, PluginFieldType::kINT64, 1)};
    PluginFieldCollection const fc{static_cast<int32_t>(fields.size()), fields.data()};
    return std::unique_ptr<IPluginV3>(creator->createPlugin("live_tile_test", &fc, TensorRTPhase::kRUNTIME));
}

std::vector<int32_t> offeredTactics(IPluginV3& plugin)
{
    auto* build = static_cast<IPluginV3OneBuild*>(plugin.getCapabilityInterface(PluginCapabilityType::kBUILD));
    std::vector<int32_t> tactics(static_cast<size_t>(build->getNbTactics()));
    EXPECT_EQ(build->getValidTactics(tactics.data(), static_cast<int32_t>(tactics.size())), 0);
    return tactics;
}

// First table shape of this device that the loaded artifact can run.
Int4LiveTileRow const* firstUsableRow(Int4LiveTileTable table)
{
    for (size_t i = 0; i < table.count; ++i)
    {
        if (table.rows[i].groupSize != 32 || kHasGroup32)
        {
            return &table.rows[i];
        }
    }
    return nullptr;
}

class ScopedEnv
{
public:
    ScopedEnv(char const* name, char const* value)
        : mName(name)
    {
        test::setEnv(name, value);
    }
    ~ScopedEnv()
    {
        test::unsetEnv(mName);
    }

private:
    char const* mName;
};

TEST(Int4LiveTilePluginTest, MeasuredShapeOffersOnlyTheLiveTileTactic)
{
    ASSERT_NE(test::loadPluginLibrary(), nullptr);
    Int4LiveTileRow const* const row = firstUsableRow(int4LiveTileTable(testDevice()));
    if (row == nullptr)
    {
        GTEST_SKIP() << "No live-tile table for this device";
    }
    auto plugin = createPlugin(row->n, row->k, row->groupSize);
    ASSERT_NE(plugin, nullptr);
    EXPECT_EQ(offeredTactics(*plugin), std::vector<int32_t>{kInt4LiveTileTactic});
}

TEST(Int4LiveTilePluginTest, SwitchOffOffersTheTimedVariants)
{
    ASSERT_NE(test::loadPluginLibrary(), nullptr);
    Int4LiveTileRow const* const row = firstUsableRow(int4LiveTileTable(testDevice()));
    if (row == nullptr)
    {
        GTEST_SKIP() << "No live-tile table for this device";
    }
    ScopedEnv const off(kLiveTileEnv, "0");
    auto plugin = createPlugin(row->n, row->k, row->groupSize);
    ASSERT_NE(plugin, nullptr);
    auto const tactics = offeredTactics(*plugin);
    EXPECT_GT(tactics.size(), 1u);
    for (int32_t const tactic : tactics)
    {
        EXPECT_GE(tactic, 1);
        EXPECT_LE(tactic, kNumVariants);
    }
}

TEST(Int4LiveTilePluginTest, UnmeasuredShapeOffersTheTimedVariants)
{
    ASSERT_NE(test::loadPluginLibrary(), nullptr);
    constexpr int32_t kN{384}, kK{192};
    ASSERT_EQ(int4LiveTileSelect(int4LiveTileTable(testDevice()), kN, kK, 128, 12), nullptr);
    auto plugin = createPlugin(kN, kK, 128);
    ASSERT_NE(plugin, nullptr);
    auto const tactics = offeredTactics(*plugin);
    EXPECT_GT(tactics.size(), 1u);
    EXPECT_EQ(std::count(tactics.begin(), tactics.end(), kInt4LiveTileTactic), 0);
}

TEST(Int4LiveTilePluginTest, TimedAndLiveTileTacticsAreBothAccepted)
{
    ASSERT_NE(test::loadPluginLibrary(), nullptr);
    auto plugin = createPlugin(10240, 2560, 128);
    ASSERT_NE(plugin, nullptr);
    auto* runtime = static_cast<IPluginV3OneRuntime*>(plugin->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
    EXPECT_EQ(runtime->setTactic(kInt4LiveTileTactic), 0);
    for (int32_t tactic = 0; tactic <= kNumVariants; ++tactic)
    {
        EXPECT_EQ(runtime->setTactic(tactic), 0) << tactic;
    }
    EXPECT_EQ(runtime->setTactic(kNumVariants + 1), -1);
    EXPECT_EQ(runtime->setTactic(kInt4LiveTileTactic - 1), -1);
}

inline int32_t signedNibble(std::vector<uint8_t> const& packed, int32_t n, int32_t k, int32_t kTotal)
{
    uint8_t const byte = packed[static_cast<size_t>(n / 2) * kTotal + k];
    int32_t const nibble = (n % 2 == 0) ? (byte & 0xF) : ((byte >> 4) & 0xF);
    return nibble >= 8 ? nibble - 16 : nibble;
}

template <typename T>
struct DeviceBuffer
{
    T* ptr{nullptr};
    explicit DeviceBuffer(size_t count)
    {
        EXPECT_EQ(cudaMalloc(&ptr, std::max<size_t>(count, 1) * sizeof(T)), cudaSuccess);
    }
    ~DeviceBuffer()
    {
        cudaFree(ptr);
    }
    DeviceBuffer(DeviceBuffer const&) = delete;
    DeviceBuffer& operator=(DeviceBuffer const&) = delete;
};

PluginTensorDesc desc2d(int64_t rows, int64_t cols, DataType type)
{
    PluginTensorDesc d{};
    d.dims.nbDims = 2;
    d.dims.d[0] = rows;
    d.dims.d[1] = cols;
    d.type = type;
    d.format = TensorFormat::kLINEAR;
    return d;
}

// Both ends of every row range of the shape, up to kMaxTestM, plus the
// verification row counts of one and two decode slots.
std::vector<int32_t> rowCountsOf(Int4LiveTileTable table, int32_t n, int32_t k, int32_t groupSize)
{
    std::set<int32_t> counts{12, 24};
    int32_t previousMaxM{0};
    for (size_t i = 0; i < table.count; ++i)
    {
        Int4LiveTileRow const& row = table.rows[i];
        if (row.n != n || row.k != k || row.groupSize != groupSize)
        {
            continue;
        }
        counts.insert(previousMaxM + 1);
        if (row.maxM != kInt4LiveTileOpenEnded)
        {
            counts.insert(row.maxM);
        }
        previousMaxM = row.maxM;
    }
    std::vector<int32_t> result;
    for (int32_t const m : counts)
    {
        if (m <= kMaxTestM)
        {
            result.push_back(m);
        }
    }
    return result;
}

// Runs every measured shape of the device through enqueue with the live-tile
// tactic. The reference is computed on evenly spaced output columns, which keeps
// the 262144-wide LM head affordable on the host.
TEST(Int4LiveTilePluginTest, EnqueueMatchesFp32ReferenceAcrossRowRanges)
{
    ASSERT_NE(test::loadPluginLibrary(), nullptr);
    Int4LiveTileTable const table = int4LiveTileTable(testDevice());
    if (firstUsableRow(table) == nullptr)
    {
        GTEST_SKIP() << "No live-tile table for this device";
    }
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    std::set<std::tuple<int32_t, int32_t, int32_t>> shapes;
    for (size_t i = 0; i < table.count; ++i)
    {
        if (table.rows[i].groupSize != 32 || kHasGroup32)
        {
            shapes.insert({table.rows[i].n, table.rows[i].k, table.rows[i].groupSize});
        }
    }
    for (auto const& [n, k, groupSize] : shapes)
    {
        SCOPED_TRACE(testing::Message() << "N=" << n << " K=" << k << " group=" << groupSize);
        std::vector<int32_t> const rowCounts = rowCountsOf(table, n, k, groupSize);
        int32_t const maxM = rowCounts.back();
        int32_t const scaleRows = k / groupSize;

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> activationDist(-1.f, 1.f);
        std::uniform_real_distribution<float> scaleDist(0.01f, 0.2f);
        std::vector<__half> hA(static_cast<size_t>(maxM) * k);
        std::vector<uint8_t> hPacked(static_cast<size_t>(n / 2) * k);
        std::vector<__half> hScales(static_cast<size_t>(scaleRows) * n);
        for (auto& v : hA)
        {
            v = __float2half(activationDist(rng));
        }
        for (size_t i = 0; i < hPacked.size(); i += sizeof(uint32_t))
        {
            uint32_t const word = rng();
            std::memcpy(&hPacked[i], &word, std::min(sizeof(word), hPacked.size() - i));
        }
        for (auto& v : hScales)
        {
            v = __float2half(scaleDist(rng));
        }

        int32_t const fragmentRows = kernel::int4CuteDslFragmentRows(n, k);
        DeviceBuffer<__half> dA(hA.size()), dScales(hScales.size()), dC(static_cast<size_t>(maxM) * n);
        DeviceBuffer<uint8_t> dPacked(hPacked.size());
        DeviceBuffer<int8_t> dFragments(static_cast<size_t>(fragmentRows) * 512);
        ASSERT_EQ(cudaMemcpyAsync(dA.ptr, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(
                      dScales.ptr, hScales.data(), hScales.size() * sizeof(__half), cudaMemcpyHostToDevice, stream),
            cudaSuccess);
        ASSERT_EQ(
            cudaMemcpyAsync(dPacked.ptr, hPacked.data(), hPacked.size(), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(kernel::launchModelOptInt4CuteDslRepack(dPacked.ptr, dFragments.ptr, n, k, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        int64_t const lockBytes = static_cast<int64_t>(divUp(maxM, 16)) * divUp(n, 128) * sizeof(int32_t);
        auto plugin = createPlugin(n, k, groupSize, lockBytes);
        ASSERT_NE(plugin, nullptr);
        auto* runtime
            = static_cast<IPluginV3OneRuntime*>(plugin->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
        ASSERT_EQ(runtime->setTactic(kInt4LiveTileTactic), 0);
        std::unique_ptr<IPluginV3> attached(runtime->attachToContext(nullptr));
        ASSERT_NE(attached, nullptr);
        auto* rt = static_cast<IPluginV3OneRuntime*>(attached->getCapabilityInterface(PluginCapabilityType::kRUNTIME));

        std::vector<int32_t> columns;
        for (int32_t c = 0; c < kReferenceColumns; ++c)
        {
            columns.push_back(static_cast<int32_t>(static_cast<int64_t>(c) * (n - 1) / (kReferenceColumns - 1)));
        }
        std::vector<float> weightColumn(static_cast<size_t>(k));
        for (int32_t const m : rowCounts)
        {
            std::array<PluginTensorDesc, 3> const in{desc2d(m, k, DataType::kHALF),
                desc2d(fragmentRows, 512, DataType::kINT8), desc2d(scaleRows, n, DataType::kHALF)};
            PluginTensorDesc const out = desc2d(m, n, DataType::kHALF);
            std::array<void const*, 3> const inputs{dA.ptr, dFragments.ptr, dScales.ptr};
            std::array<void*, 1> const outputs{dC.ptr};
            ASSERT_EQ(cudaMemsetAsync(dC.ptr, 0, static_cast<size_t>(m) * n * sizeof(__half), stream), cudaSuccess);
            ASSERT_EQ(rt->onShapeChange(in.data(), 3, &out, 1), 0) << "M=" << m;
            ASSERT_EQ(rt->enqueue(in.data(), &out, inputs.data(), outputs.data(), nullptr, stream), 0) << "M=" << m;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            std::vector<__half> hC(static_cast<size_t>(m) * n);
            ASSERT_EQ(cudaMemcpy(hC.data(), dC.ptr, hC.size() * sizeof(__half), cudaMemcpyDeviceToHost), cudaSuccess);

            float maxDiff{0.f}, refMax{0.f};
            for (int32_t const column : columns)
            {
                for (int32_t kk = 0; kk < k; ++kk)
                {
                    weightColumn[kk] = static_cast<float>(signedNibble(hPacked, column, kk, k))
                        * __half2float(hScales[static_cast<size_t>(kk / groupSize) * n + column]);
                }
                for (int32_t row = 0; row < m; ++row)
                {
                    float reference{0.f};
                    __half const* const a = hA.data() + static_cast<size_t>(row) * k;
                    for (int32_t kk = 0; kk < k; ++kk)
                    {
                        reference += __half2float(a[kk]) * weightColumn[kk];
                    }
                    float const got = __half2float(hC[static_cast<size_t>(row) * n + column]);
                    ASSERT_TRUE(std::isfinite(got)) << "M=" << m << " row=" << row << " column=" << column;
                    maxDiff = std::max(maxDiff, std::abs(got - reference));
                    refMax = std::max(refMax, std::abs(reference));
                }
            }
            EXPECT_LT(maxDiff / (refMax + 1e-8f), 0.05f) << "M=" << m << " maxDiff=" << maxDiff << " refMax=" << refMax;
        }
    }
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Given Int4GroupwiseGemmPluginV2 fields with output width N = 130, K = 256 and group size 128, restored for the
// runtime phase as from an engine built before the plugin checked the output width,
// When the creator rebuilds the plugin twice and the plugin is enqueued at M = 1 to 4, which route to the GEMV, and
// at M = 16, which routes to the GEMM,
// Then both creations return a plugin, the first run in this process logs the output width once, the GEMV launches
// match an FP32 host reference, and the GEMM launch is refused without leaving an error on the stream.
TEST(Int4LiveTilePluginTest, OutputWidthNotAMultipleOf8KeepsTheGemvAndRefusesTheGemm)
{
    ASSERT_NE(test::loadPluginLibrary(), nullptr);
    constexpr int32_t n{130};
    constexpr int32_t k{256};
    constexpr int32_t groupSize{128};
    constexpr int32_t gemmM{16};
    constexpr int32_t scaleRows{k / groupSize};
    std::string const reason = "the engine has output width " + std::to_string(n) + ",";
    // The plugin logs the reason once per process, so only the first run of this test can see it.
    static bool sFirstRun{true};
    bool const firstRun = std::exchange(sFirstRun, false);

    int64_t const lockBytes = static_cast<int64_t>(divUp(gemmM, 16)) * divUp(n, 128) * sizeof(int32_t);
    testing::internal::CaptureStderr();
    auto plugin = createPlugin(n, k, groupSize, lockBytes);
    std::string const firstLog = testing::internal::GetCapturedStderr();
    ASSERT_NE(plugin, nullptr);
    EXPECT_EQ(firstLog.find(reason) != std::string::npos, firstRun) << firstLog;
    testing::internal::CaptureStderr();
    auto const again = createPlugin(n, k, groupSize, lockBytes);
    std::string const repeatLog = testing::internal::GetCapturedStderr();
    EXPECT_NE(again, nullptr);
    EXPECT_EQ(repeatLog.find(reason), std::string::npos) << repeatLog;

    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> activationDist(-1.f, 1.f);
    std::uniform_real_distribution<float> scaleDist(0.01f, 0.2f);
    std::vector<__half> hA(static_cast<size_t>(gemmM) * k);
    std::vector<uint8_t> hPacked(static_cast<size_t>(n / 2) * k);
    std::vector<__half> hScales(static_cast<size_t>(scaleRows) * n);
    for (auto& v : hA)
    {
        v = __float2half(activationDist(rng));
    }
    for (auto& v : hPacked)
    {
        v = static_cast<uint8_t>(rng());
    }
    for (auto& v : hScales)
    {
        v = __float2half(scaleDist(rng));
    }
    int32_t const fragmentRows = kernel::int4CuteDslFragmentRows(n, k);
    DeviceBuffer<__half> dA(hA.size()), dScales(hScales.size()), dC(static_cast<size_t>(gemmM) * n);
    DeviceBuffer<uint8_t> dPacked(hPacked.size());
    DeviceBuffer<int8_t> dFragments(static_cast<size_t>(fragmentRows) * 512);
    ASSERT_EQ(
        cudaMemcpyAsync(dA.ptr, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(dScales.ptr, hScales.data(), hScales.size() * sizeof(__half), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(dPacked.ptr, hPacked.data(), hPacked.size(), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(kernel::launchModelOptInt4CuteDslRepack(dPacked.ptr, dFragments.ptr, n, k, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    auto* runtime = static_cast<IPluginV3OneRuntime*>(plugin->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
    std::unique_ptr<IPluginV3> attached(runtime->attachToContext(nullptr));
    ASSERT_NE(attached, nullptr);
    auto* rt = static_cast<IPluginV3OneRuntime*>(attached->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
    std::array<void const*, 3> const inputs{dA.ptr, dFragments.ptr, dScales.ptr};
    std::array<void*, 1> const outputs{dC.ptr};
    auto enqueueRows = [&](int32_t m) {
        std::array<PluginTensorDesc, 3> const in{desc2d(m, k, DataType::kHALF),
            desc2d(fragmentRows, 512, DataType::kINT8), desc2d(scaleRows, n, DataType::kHALF)};
        PluginTensorDesc const out = desc2d(m, n, DataType::kHALF);
        EXPECT_EQ(rt->onShapeChange(in.data(), 3, &out, 1), 0) << "M=" << m;
        return rt->enqueue(in.data(), &out, inputs.data(), outputs.data(), nullptr, stream);
    };

    for (int32_t m = 1; m <= 4; ++m)
    {
        ASSERT_EQ(cudaMemsetAsync(dC.ptr, 0, static_cast<size_t>(m) * n * sizeof(__half), stream), cudaSuccess);
        ASSERT_EQ(enqueueRows(m), 0) << "M=" << m;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess) << "M=" << m;
        std::vector<__half> hC(static_cast<size_t>(m) * n);
        ASSERT_EQ(cudaMemcpy(hC.data(), dC.ptr, hC.size() * sizeof(__half), cudaMemcpyDeviceToHost), cudaSuccess);
        float maxDiff{0.f}, refMax{0.f};
        for (int32_t column = 0; column < n; ++column)
        {
            for (int32_t row = 0; row < m; ++row)
            {
                float reference{0.f};
                for (int32_t kk = 0; kk < k; ++kk)
                {
                    reference += __half2float(hA[static_cast<size_t>(row) * k + kk])
                        * static_cast<float>(signedNibble(hPacked, column, kk, k))
                        * __half2float(hScales[static_cast<size_t>(kk / groupSize) * n + column]);
                }
                float const got = __half2float(hC[static_cast<size_t>(row) * n + column]);
                ASSERT_TRUE(std::isfinite(got)) << "M=" << m << " row=" << row << " column=" << column;
                maxDiff = std::max(maxDiff, std::abs(got - reference));
                refMax = std::max(refMax, std::abs(reference));
            }
        }
        EXPECT_LT(maxDiff / (refMax + 1e-8f), 0.05f) << "M=" << m << " maxDiff=" << maxDiff << " refMax=" << refMax;
    }

    EXPECT_NE(enqueueRows(gemmM), 0);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

//! The live-tile tile the device table gives shape (n, k, groupSize) at @p m rows, or nullptr.
Int4LiveTileRow const* liveTileRowAt(Int4LiveTileTable table, int32_t n, int32_t k, int32_t groupSize, int32_t m)
{
    for (size_t i = 0; i < table.count; ++i)
    {
        Int4LiveTileRow const& row = table.rows[i];
        if (row.n == n && row.k == k && row.groupSize == groupSize
            && (row.maxM == kInt4LiveTileOpenEnded || m <= row.maxM))
        {
            return &row;
        }
    }
    return nullptr;
}

// Given a measured shape whose live tile splits K at 128 rows but not at 2048,
// When rows 512..639 are enqueued alone while an exact chunk of a 2048-row prefix is armed (edgellmExactChunkPrefill),
// Then they are bit-identical to the same rows of the 2048-row enqueue: the chunk runs the whole prefix's variant.
TEST(Int4LiveTilePluginTest, ExactChunkRunsTheWholePrefixVariantBitForBit)
{
    constexpr int32_t kFullRows{2048};
    constexpr int32_t kChunkStart{512};
    constexpr int32_t kChunkRows{128};
    void* const library = test::loadPluginLibrary();
    ASSERT_NE(library, nullptr);
    using ExactChunkFn = int64_t (*)(int32_t, uint64_t, uint64_t, int64_t, int32_t);
    auto const exactChunk
        = reinterpret_cast<ExactChunkFn>(getDynamicLibrarySymbol(library, "edgellmExactChunkPrefill"));
    ASSERT_NE(exactChunk, nullptr);
    Int4LiveTileTable const table = int4LiveTileTable(testDevice());
    Int4LiveTileRow const* shape = nullptr;
    for (size_t i = 0; i < table.count && shape == nullptr; ++i)
    {
        Int4LiveTileRow const& row = table.rows[i];
        Int4LiveTileRow const* const chunkTile = liveTileRowAt(table, row.n, row.k, row.groupSize, kChunkRows);
        Int4LiveTileRow const* const fullTile = liveTileRowAt(table, row.n, row.k, row.groupSize, kFullRows);
        if ((row.groupSize != 32 || kHasGroup32) && chunkTile != nullptr && fullTile != nullptr
            && chunkTile->tile.splitK > 1 && fullTile->tile.splitK == 1)
        {
            shape = &row;
        }
    }
    if (shape == nullptr)
    {
        GTEST_SKIP() << "No live-tile shape of this device splits K at " << kChunkRows << " rows only";
    }
    int32_t const n = shape->n;
    int32_t const k = shape->k;
    int32_t const groupSize = shape->groupSize;
    SCOPED_TRACE(testing::Message() << "N=" << n << " K=" << k << " group=" << groupSize);
    cudaStream_t stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    std::mt19937 rng(11);
    std::uniform_real_distribution<float> activationDist(-1.f, 1.f);
    std::uniform_real_distribution<float> scaleDist(0.01f, 0.2f);
    int32_t const scaleRows = k / groupSize;
    std::vector<__half> hA(static_cast<size_t>(kFullRows) * k);
    std::vector<uint8_t> hPacked(static_cast<size_t>(n / 2) * k);
    std::vector<__half> hScales(static_cast<size_t>(scaleRows) * n);
    for (auto& v : hA)
    {
        v = __float2half(activationDist(rng));
    }
    for (size_t i = 0; i < hPacked.size(); i += sizeof(uint32_t))
    {
        uint32_t const word = rng();
        std::memcpy(&hPacked[i], &word, std::min(sizeof(word), hPacked.size() - i));
    }
    for (auto& v : hScales)
    {
        v = __float2half(scaleDist(rng));
    }
    int32_t const fragmentRows = kernel::int4CuteDslFragmentRows(n, k);
    DeviceBuffer<__half> dA(hA.size()), dScales(hScales.size()), dFull(static_cast<size_t>(kFullRows) * n),
        dChunk(static_cast<size_t>(kChunkRows) * n);
    DeviceBuffer<uint8_t> dPacked(hPacked.size());
    DeviceBuffer<int8_t> dFragments(static_cast<size_t>(fragmentRows) * 512);
    ASSERT_EQ(
        cudaMemcpyAsync(dA.ptr, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(dScales.ptr, hScales.data(), hScales.size() * sizeof(__half), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(dPacked.ptr, hPacked.data(), hPacked.size(), cudaMemcpyHostToDevice, stream), cudaSuccess);
    ASSERT_EQ(kernel::launchModelOptInt4CuteDslRepack(dPacked.ptr, dFragments.ptr, n, k, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    int64_t const lockBytes = static_cast<int64_t>(divUp(kFullRows, 16)) * divUp(n, 128) * sizeof(int32_t);
    auto plugin = createPlugin(n, k, groupSize, lockBytes);
    ASSERT_NE(plugin, nullptr);
    auto* runtime = static_cast<IPluginV3OneRuntime*>(plugin->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
    ASSERT_EQ(runtime->setTactic(kInt4LiveTileTactic), 0);
    std::unique_ptr<IPluginV3> attached(runtime->attachToContext(nullptr));
    ASSERT_NE(attached, nullptr);
    auto* rt = static_cast<IPluginV3OneRuntime*>(attached->getCapabilityInterface(PluginCapabilityType::kRUNTIME));
    auto enqueue = [&](int32_t m, __half const* a, __half* c) {
        std::array<PluginTensorDesc, 3> const in{desc2d(m, k, DataType::kHALF),
            desc2d(fragmentRows, 512, DataType::kINT8), desc2d(scaleRows, n, DataType::kHALF)};
        PluginTensorDesc const out = desc2d(m, n, DataType::kHALF);
        std::array<void const*, 3> const inputs{a, dFragments.ptr, dScales.ptr};
        std::array<void*, 1> const outputs{c};
        EXPECT_EQ(rt->onShapeChange(in.data(), 3, &out, 1), 0);
        EXPECT_EQ(rt->enqueue(in.data(), &out, inputs.data(), outputs.data(), nullptr, stream), 0);
    };
    enqueue(kFullRows, dA.ptr, dFull.ptr);
    ASSERT_EQ(exactChunk(kEdgellmExactChunkBegin, 1, 77, kFullRows, kChunkStart), 0);
    enqueue(kChunkRows, dA.ptr + static_cast<size_t>(kChunkStart) * k, dChunk.ptr);
    exactChunk(kEdgellmExactChunkRelease, 1, 0, 0, 0);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    size_t const count = static_cast<size_t>(kChunkRows) * n;
    std::vector<uint16_t> want(count), got(count);
    ASSERT_EQ(cudaMemcpy(want.data(), dFull.ptr + static_cast<size_t>(kChunkStart) * n, count * sizeof(__half),
                  cudaMemcpyDeviceToHost),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpy(got.data(), dChunk.ptr, count * sizeof(__half), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(std::count_if(
                  want.begin(), want.end(), [&, i = size_t{0}](uint16_t value) mutable { return value != got[i++]; }),
        0);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

} // namespace
} // namespace trt_edgellm::plugins

#endif // CUTE_DSL_INT4_FP16_GEMM_ENABLED
