#!/usr/bin/env python3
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
"""Write the Int4GroupwiseGemmPluginV2 live-tile table from bench output.

Input is the stdout of one or more runs of the kernel bench
(`unitTestCuteDslKernels --gtest_filter='Int4Fp16GemmGemvCrossoverBench.*'` with
`EDGELLM_INT4_CROSSOVER_BENCH=1` and `EDGELLM_INT4_BENCH_MAX_M=8192`) on one
device. Output is `int4LiveTileTableSm<NN>.inc`: for every measured
(N, K, group size) the fastest GEMM variant per row-count range.

Usage, on the device and with the kernel archive the table is for (GPU otherwise
idle, nothing compiling; at least two runs):

    for run in 1 2; do
      EDGELLM_INT4_CROSSOVER_BENCH=1 EDGELLM_INT4_BENCH_MODEL=e4b \
      EDGELLM_INT4_BENCH_GROUP=32 EDGELLM_INT4_BENCH_MAX_M=8192 \
      ./build/bin/unitTests/unitTestCuteDslKernels \
        --gtest_filter='Int4Fp16GemmGemvCrossoverBench.*' > run$run.csv
    done
    python3 scripts/int4_live_tile_table.py run1.csv run2.csv --sm 87 \
      --note "<device, date, kernel archive>" \
      --out cpp/plugins/int4GroupwiseGemmPluginV2/int4LiveTileTableSm87.inc

The timings belong to the generated kernel objects, so a table is valid for one
kernel archive; name it in `--note` and regenerate when the archive changes.

Each measured M closes a range: the variant chosen at M serves the row counts
above the previous measured M up to M, and the last one serves every larger M.
A variant keeps the next range when it is within `--tolerance` of that range's
fastest, so near-ties do not split ranges. A variant's time is its slowest
input run: some variants land on a slower mode in one process and a faster one
in the next, and the table should not depend on which. Deterministic for a
given input.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

_KERNEL = re.compile(r"^gemm_(\d+)x128x64_s(\d+)_sk(\d+)$")
_HEADER = """\
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Fastest INT4 W4A16 GEMM variant per (N, K, group size) and row count on SM{sm}.
// Written by scripts/int4_live_tile_table.py from int4Fp16GemmGemvCrossoverBench
// output; regenerate instead of editing.
{notes}// {{N, K, group size, max M, {{tile M, stages, split-K}}}}
"""


def read_runs(paths: list[Path], sm: int, max_rel_err: float) -> dict:
    """Return {(group, N, K): {M: {tile: [median_us per run]}}} for valid GEMM rows."""
    times: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in paths:
        for line in path.read_text().splitlines():
            fields = line.strip().split(",")
            if len(fields) != 16 or fields[0] != "int4_crossover" or fields[
                    1] != f"sm{sm}":
                continue
            match = _KERNEL.match(fields[9])
            if match is None:
                continue
            median_us, rel_err = float(fields[10]), float(fields[11])
            if median_us <= 0.0 or rel_err < 0.0 or rel_err > max_rel_err:
                continue
            shape = (int(fields[2]), int(fields[6]), int(fields[7]))
            tile = tuple(int(x) for x in match.groups())
            times[shape][int(fields[8])][tile].append(median_us)
    return times


def choose(per_m: dict, tolerance: float,
           runs: int) -> list[tuple[int, tuple, float, float]]:
    """Return [(M, tile, tile_us, best_us)] ascending in M."""
    chosen = []
    previous = None
    for m in sorted(per_m):
        worst = {
            tile: max(samples)
            for tile, samples in per_m[m].items() if len(samples) == runs
        }
        best = min(worst, key=lambda tile: (worst[tile], tile))
        tile = best
        if previous in worst and worst[previous] <= worst[best] * (1.0 +
                                                                   tolerance):
            tile = previous
        chosen.append((m, tile, worst[tile], worst[best]))
        previous = tile
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs",
                        nargs="+",
                        type=Path,
                        help="bench stdout files from one device")
    parser.add_argument("--sm",
                        type=int,
                        required=True,
                        help="compute capability, e.g. 87")
    parser.add_argument("--out",
                        type=Path,
                        required=True,
                        help="path of the .inc file to write")
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--max-rel-err", type=float, default=0.05)
    parser.add_argument("--note",
                        action="append",
                        default=[],
                        help="provenance line for the file header")
    args = parser.parse_args()

    times = read_runs(args.runs, args.sm, args.max_rel_err)
    if not times:
        print(f"no sm{args.sm} GEMM rows in the input", file=sys.stderr)
        return 1

    lines = []
    for group, n, k in sorted(times):
        chosen = choose(times[(group, n, k)], args.tolerance, len(args.runs))
        for index, (m, tile, tile_us, best_us) in enumerate(chosen):
            print(
                f"g{group} {n}x{k} M={m}: {tile[0]}x128x64_s{tile[1]}_sk{tile[2]} "
                f"{tile_us:.1f} us (fastest {best_us:.1f})")
            last = index + 1 == len(chosen)
            if not last and chosen[index + 1][1] == tile:
                continue
            max_m = "kInt4LiveTileOpenEnded" if last else str(m)
            lines.append(
                f"{{{n}, {k}, {group}, {max_m}, {{{tile[0]}, {tile[1]}, {tile[2]}}}}},"
            )

    notes = "".join(f"// {note}\n" for note in args.note)
    args.out.write_text(
        _HEADER.format(sm=args.sm, notes=notes) + "\n".join(lines) + "\n")
    print(f"wrote {len(lines)} rows for {len(times)} shapes to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
