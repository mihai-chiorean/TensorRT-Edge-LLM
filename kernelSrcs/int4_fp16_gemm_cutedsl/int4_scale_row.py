# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Scale-row index of a K tile for the INT4 (W4A16) kernels, without division.

A group size that is a multiple of the 64-wide K tile is a run-time argument of
the GEMM and GEMV wrappers. The row of tile ``t`` is ``t // tiles_per_group``;
SM8x has no integer divide instruction, so the kernels take a multiplier
computed once on the host and use ``(t * m) >> SCALE_ROW_SHIFT`` instead.

With ``m = ceil(2**SCALE_ROW_SHIFT / d)`` the result equals ``t // d`` while
``t * (d - 1) < 2**SCALE_ROW_SHIFT``, and ``t * m`` fits in 32 bits while
``t < 2**11``. Both hold for ``K < 2**16``: ``t < K / 64`` and ``d <= K / 64``.

The helpers take Python ints or DSL ``Int32`` values.
"""

SCALE_ROW_SHIFT = 20


def scale_row_multiplier(tiles_per_group):
    return (tiles_per_group + ((1 << SCALE_ROW_SHIFT) - 1)) // tiles_per_group


def scale_row_of_tile(tile, multiplier):
    return (tile * multiplier) >> SCALE_ROW_SHIFT
