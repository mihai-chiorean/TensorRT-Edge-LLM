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

#include "kernels/speculative/gemma4MTPRuntimeKernels.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

using namespace trt_edgellm::kernel;

namespace
{

//! Top-token probability of each row as the decoder derives it: the reciprocal of the row's summed partials.
std::vector<float> topTokenProbabilities(
    std::vector<float> const& logits, std::vector<int32_t> const& topTokenIds, int32_t vocabSize)
{
    auto const batchSize = static_cast<int32_t>(topTokenIds.size());
    float* deviceLogits = nullptr;
    int32_t* deviceTopTokenIds = nullptr;
    float* devicePartials = nullptr;
    size_t const partialCount = static_cast<size_t>(batchSize) * kGemma4MTPExpSumBlocks;
    EXPECT_EQ(cudaMalloc(&deviceLogits, logits.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&deviceTopTokenIds, topTokenIds.size() * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&devicePartials, partialCount * sizeof(float)), cudaSuccess);
    cudaStream_t stream{};
    EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    EXPECT_EQ(
        cudaMemcpyAsync(deviceLogits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
        cudaSuccess);
    EXPECT_EQ(cudaMemcpyAsync(deviceTopTokenIds, topTokenIds.data(), topTokenIds.size() * sizeof(int32_t),
                  cudaMemcpyHostToDevice, stream),
        cudaSuccess);

    launchGemma4MTPTopTokenExpSums(deviceLogits, deviceTopTokenIds, devicePartials, batchSize, vocabSize, stream);

    std::vector<float> partials(partialCount);
    EXPECT_EQ(
        cudaMemcpyAsync(partials.data(), devicePartials, partialCount * sizeof(float), cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaStreamDestroy(stream);
    cudaFree(deviceLogits);
    cudaFree(deviceTopTokenIds);
    cudaFree(devicePartials);

    std::vector<float> probabilities(static_cast<size_t>(batchSize));
    for (int32_t batchIdx = 0; batchIdx < batchSize; ++batchIdx)
    {
        auto const first = partials.begin() + static_cast<ptrdiff_t>(batchIdx) * kGemma4MTPExpSumBlocks;
        probabilities[static_cast<size_t>(batchIdx)]
            = 1.0F / std::accumulate(first, first + kGemma4MTPExpSumBlocks, 0.0F);
    }
    return probabilities;
}

double referenceProbability(float const* row, int32_t vocabSize, int32_t topTokenId)
{
    double sum{0.0};
    for (int32_t token = 0; token < vocabSize; ++token)
    {
        sum += std::exp(static_cast<double>(row[token]) - row[topTokenId]);
    }
    return 1.0 / sum;
}

} // namespace

// Given logits rows of different sharpness, over a vocabulary that does not divide into the kernel's blocks
// When the partial sums are reduced the way the decoder reduces them
// Then each row yields the softmax probability of its top token
TEST(Gemma4MTPTopTokenExpSums, MatchesTheSoftmaxProbabilityOfTheTopToken)
{
    constexpr int32_t kVocabSize{4099};
    constexpr int32_t kBatchSize{3};
    std::vector<float> logits(static_cast<size_t>(kBatchSize) * kVocabSize);
    std::vector<int32_t> const topTokenIds{17, 4098, 2048};
    float const peaks[kBatchSize] = {12.0F, 3.0F, 0.5F};
    for (int32_t batchIdx = 0; batchIdx < kBatchSize; ++batchIdx)
    {
        for (int32_t token = 0; token < kVocabSize; ++token)
        {
            float const background = -4.0F + 3.0F * static_cast<float>((token * 37 + batchIdx) % 101) / 101.0F;
            logits[static_cast<size_t>(batchIdx) * kVocabSize + token]
                = token == topTokenIds[static_cast<size_t>(batchIdx)] ? peaks[batchIdx] : background;
        }
    }

    std::vector<float> const probabilities = topTokenProbabilities(logits, topTokenIds, kVocabSize);

    for (int32_t batchIdx = 0; batchIdx < kBatchSize; ++batchIdx)
    {
        double const expected = referenceProbability(logits.data() + static_cast<size_t>(batchIdx) * kVocabSize,
            kVocabSize, topTokenIds[static_cast<size_t>(batchIdx)]);
        EXPECT_NEAR(probabilities[static_cast<size_t>(batchIdx)], expected, 1e-4 * expected) << "row " << batchIdx;
    }
}

// Given a row whose other tokens are masked to negative infinity
// When its partial sums are reduced
// Then the masked tokens contribute nothing and the top token's probability is one
TEST(Gemma4MTPTopTokenExpSums, MaskedTokensContributeNothing)
{
    constexpr int32_t kVocabSize{1000};
    std::vector<float> logits(kVocabSize, -std::numeric_limits<float>::infinity());
    logits[123] = 7.0F;

    std::vector<float> const probabilities = topTokenProbabilities(logits, {123}, kVocabSize);

    EXPECT_FLOAT_EQ(probabilities[0], 1.0F);
}
