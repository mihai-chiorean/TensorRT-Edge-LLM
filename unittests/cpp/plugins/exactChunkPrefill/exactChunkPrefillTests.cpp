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

#include "common/dynamicLibrary.h"
#include "plugins/utils/exactChunkPrefill.h"
#include "testPluginLoader.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <thread>

using namespace trt_edgellm;

namespace
{

using ExactChunkFn = int64_t (*)(int32_t, uint64_t, uint64_t, int64_t, int32_t);
constexpr uint64_t kOwner{0x1000};
constexpr uint64_t kOtherOwner{0x2000};

class ExactChunkPrefillTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        void* const library = test::loadPluginLibrary();
        ASSERT_NE(library, nullptr) << test::pluginLoadError();
        mCall = reinterpret_cast<ExactChunkFn>(getDynamicLibrarySymbol(library, "edgellmExactChunkPrefill"));
        ASSERT_NE(mCall, nullptr);
    }

    void TearDown() override
    {
        if (mCall != nullptr)
        {
            mCall(kEdgellmExactChunkEnd, 0, 0, 0, 0);
            mCall(kEdgellmExactChunkRelease, kOwner, 0, 0, 0);
            mCall(kEdgellmExactChunkRelease, kOtherOwner, 0, 0, 0);
        }
    }

    int64_t rowsHint() const
    {
        return mCall(kEdgellmExactChunkRowsHint, 0, 0, 0, 0);
    }

    ExactChunkFn mCall{nullptr};
};

TEST_F(ExactChunkPrefillTest, RowsHintIsTheWholePrefixOnlyWhileArmed)
{
    // Given nothing armed, kernels size themselves for their own rows
    EXPECT_EQ(rowsHint(), 0);

    // When a chunk starting at row 128 of a 5504-row prefix is armed
    ASSERT_EQ(mCall(kEdgellmExactChunkBegin, kOwner, 1, 5504, 128), 0);

    // Then kernels size themselves for 5504 rows until it is disarmed
    EXPECT_EQ(rowsHint(), 5504);
    EXPECT_EQ(mCall(kEdgellmExactChunkEnd, 0, 0, 0, 0), 0);
    EXPECT_EQ(rowsHint(), 0);
}

TEST_F(ExactChunkPrefillTest, ArmingAppliesOnlyToTheThreadThatEnqueuesThePrefill)
{
    // Given a chunk armed on this thread
    ASSERT_EQ(mCall(kEdgellmExactChunkBegin, kOwner, 1, 5504, 128), 0);

    // When another runtime's thread runs its own prefill meanwhile
    int64_t otherThreadHint{-1};
    std::thread([&] { otherThreadHint = rowsHint(); }).join();

    // Then its kernels see no hint, and this thread's is unchanged
    EXPECT_EQ(otherThreadHint, 0);
    EXPECT_EQ(rowsHint(), 5504);
}

TEST_F(ExactChunkPrefillTest, AnotherOwnersReleaseLeavesTheArmedChunk)
{
    // Given owner A armed and owner B holding a session of its own
    ASSERT_EQ(mCall(kEdgellmExactChunkBegin, kOtherOwner, 9, 1024, 0), 0);
    ASSERT_EQ(mCall(kEdgellmExactChunkBegin, kOwner, 1, 5504, 128), 0);

    // When owner B releases its history
    EXPECT_EQ(mCall(kEdgellmExactChunkRelease, kOtherOwner, 0, 0, 0), 0);

    // Then owner A's chunk is still armed; only its own release disarms it
    EXPECT_EQ(rowsHint(), 5504);
    EXPECT_EQ(mCall(kEdgellmExactChunkRelease, kOwner, 0, 0, 0), 0);
    EXPECT_EQ(rowsHint(), 0);
}

TEST_F(ExactChunkPrefillTest, ChunksOutsideThePrefixAreRefused)
{
    EXPECT_EQ(mCall(kEdgellmExactChunkBegin, kOwner, 1, 0, 0), -1);
    EXPECT_EQ(mCall(kEdgellmExactChunkBegin, kOwner, 1, 256, 256), -1);
    EXPECT_EQ(mCall(kEdgellmExactChunkBegin, kOwner, 1, 256, -1), -1);
    EXPECT_EQ(mCall(kEdgellmExactChunkBegin, 0, 1, 256, 0), -1);
    EXPECT_EQ(rowsHint(), 0);
    EXPECT_EQ(mCall(99, 0, 0, 0, 0), -1);
}

TEST_F(ExactChunkPrefillTest, ReleaseLeavesNoHistory)
{
    ASSERT_EQ(mCall(kEdgellmExactChunkBegin, kOwner, 2, 1024, 0), 0);
    EXPECT_EQ(mCall(kEdgellmExactChunkRelease, kOwner, 0, 0, 0), 0);
    EXPECT_EQ(mCall(kEdgellmExactChunkBytes, kOwner, 0, 0, 0), 0);
    EXPECT_EQ(mCall(kEdgellmExactChunkBytes, 0, 0, 0, 0), 0);
    EXPECT_EQ(rowsHint(), 0);
    EXPECT_GE(mCall(kEdgellmExactChunkFallbacks, 0, 0, 0, 0), 0);
}

TEST_F(ExactChunkPrefillTest, TeardownReleaseDisarmsAndFreesTheOwner)
{
    // Given an owner destroyed between two chunks of its prefix
    ASSERT_EQ(mCall(kEdgellmExactChunkBegin, kOwner, 3, 1024, 128), 0);

    // When its teardown releases it
    EXPECT_EQ(mCall(kEdgellmExactChunkReleaseAtTeardown, kOwner, 0, 0, 0), 0);

    // Then nothing of it stays armed or allocated
    EXPECT_EQ(rowsHint(), 0);
    EXPECT_EQ(mCall(kEdgellmExactChunkBytes, kOwner, 0, 0, 0), 0);
}

} // namespace
