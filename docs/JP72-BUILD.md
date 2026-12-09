<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native build on Jetson Orin NX — JetPack 7.2 / CUDA 13.2 / sm_87

Reproducible record of the native toolchain build of this fork on a Jetson
Orin NX 16 GB running JetPack 7.2. Written against branch
`feat/jp72-cuda13-sm87` (upstream base `bb29145` = v0.10.0).

## Headline: no port was required

Upstream **v0.10.0 (`bb29145`) already lists Jetson Orin on JetPack 7.2 /
CUDA 13.2 as an `Official` platform** — see
`docs/source/user_guide/getting_started/support-matrix.md`:

| Platform | Level | OS / SDK | CUDA Toolkit | TensorRT |
|---|---|---|---|---|
| Jetson Orin | **Official** | **JetPack 7.2** | **13.2** | JetPack package |
| Jetson Orin | Compatible | JetPack 6.2+ | 12.6 | JetPack package |

JetPack 7.2 Orin is *better* supported than the JP6.2 path used previously,
which upstream classifies only as `Compatible`. `installation.md` ships an
exact `JetPack 7.2 Orin` CMake recipe.

**Zero source changes were needed for JP7.2 / CUDA 13.2 / sm_87.** This
document is the only commit produced by the JP7.2 bring-up. The three existing
fork commits (`ec2d6cf`, `66051d8`, `f9368b9`) build unmodified on CUDA 13.2 —
none of them contain CUDA-version-specific code.

### Rebase vs. patch

Not applicable in either direction. As of this build, upstream
`NVIDIA/TensorRT-Edge-LLM` `main`, `release/0.10.0` and tag `v0.10.0` all point
at `bb29145` — the base we are already on. There is no newer upstream base to
rebase onto, and no patching of `bb29145` was necessary. Verified with:

```bash
git ls-remote --heads --tags https://github.com/NVIDIA/TensorRT-Edge-LLM.git
# refs/heads/main            bb291453bc10d9bd1142070c605e090d4e483ee2
# refs/heads/release/0.10.0  bb291453bc10d9bd1142070c605e090d4e483ee2
```

### The three JP6.2 workarounds, and what replaced them

| JP6.2 / CUDA 12.6 workaround | JP7.2 / CUDA 13.2 resolution |
|---|---|
| Hand-built SM87/CUDA-12 CuTe DSL kernel archive (upstream shipped none) | **Not needed.** `kernelSrcs/cuteDSLPrebuilt/cutedsl_aarch64_sm_87_cuda13.tar.gz` ships in the tree and CMake auto-extracts it. There is no `..._sm_87_cuda12.tar.gz`, which is exactly why JP6.2 needed a hand-built archive. |
| `python3.10-venv` | `python3.12-venv`. `pyproject.toml` declares `requires-python = ">=3.10"` and a `Programming Language :: Python :: 3.12` classifier. Python 3.10 is **not** required. |
| `libcurand-dev-12-6` | `libcurand-dev-13-2` (`10.4.2.66-1`), present in the stock JetPack 7.2 apt sources. |

No side-by-side CUDA toolkit and no sbsa apt repo were required. The
JetPack-owned CUDA 13.2 install and L4T driver were not touched.

## Verified environment

| Component | Version |
|---|---|
| Device | `orin-nx-vqplnc`, Orin NX 16 GB, sm_87 (compute cap 8.7) |
| OS | Ubuntu 24.04.4 LTS |
| L4T | R39 rev 2.0 (JetPack 7.2), GCID 45755727 |
| CUDA Toolkit | 13.2, `nvcc` V13.2.78, at `/usr/local/cuda-13.2` |
| TensorRT | 10.16.2.10-1+cuda13.2 (`libnvinfer-dev`) |
| cuDNN | 9.20.0.46-1 (`libcudnn9-cuda-13`) |
| cuRAND dev | 10.4.2.66-1 (`libcurand-dev-13-2`) |
| CMake | 3.28.3 |
| GCC | 13.3.0 |
| Python | 3.12.3 |
| CuTe DSL artifact | prebuilt `aarch64/sm_87`, cuda13, groups `f16_moe;fmha;gdn;gemm;int4_fp16_gemm;ssd` |

## System-level changes made on the device

Re-do all of these after a reflash.

1. **apt packages** (all from stock JetPack 7.2 / Ubuntu 24.04 sources):

   ```bash
   sudo apt-get update
   sudo apt-get install -y cmake build-essential git \
       libcurand-dev-13-2 python3.12-venv python3-dev
   ```

   `python3.12-venv` pulls `python3.12-full`, `python3.12-dev`,
   `libpython3.12-dev` and friends.

2. **Python virtualenv** at `~/.venvs/tensorrt-edge-llm` (Python 3.12.3).
   Deliberately separate from `/opt/edge-conversation/venv` and
   `~/reachy-venv`, which run the live voice assistant and must not be touched.

3. **Source checkout** at `~/workspace/TensorRT-Edge-LLM-gemma-sidecars`,
   build tree at `build-jp72-sm87/`. Build tree is ~429 MB; venv ~360 MB.

Nothing else on the device was modified. No `edge-*` systemd unit,
`reachy-daemon`, CUDA install, or L4T driver was stopped, started, or
reconfigured.

### Build-host (beelink) note — device internet access

The Orin reaches the network only through the USB gadget link to the build
host, and the host had no NAT rule for that subnet, so `apt` and `pip` on the
device timed out. Add on the **build host** (in-memory, not persistent):

```bash
sudo iptables -t nat -A POSTROUTING \
    -s 192.168.55.0/24 ! -d 192.168.55.0/24 -j MASQUERADE
```

Remove with the same command and `-D` when finished. This is a build-host
change, not a device change, and it does not survive a host reboot.

## Build procedure

### 1. Source and submodules

```bash
git clone git@github.com:mihai-chiorean/TensorRT-Edge-LLM.git \
    ~/workspace/TensorRT-Edge-LLM-gemma-sidecars
cd ~/workspace/TensorRT-Edge-LLM-gemma-sidecars
git checkout feat/jp72-cuda13-sm87
git submodule update --init --recursive --depth 1
```

Submodule pins:

```text
3rdParty/NVTX          2fb879e512ed208f83c6aa4d4c96b958789edf49
3rdParty/googletest    f132c893119698e10daef8525d0ad7a3f05176f2
3rdParty/nlohmannJson  722c03495f9978eb727f480b6ea0742f652e06a9
```

> If you stage the tree by `rsync` from a build host rather than cloning,
> **do not** use an `--exclude='build*/'` pattern. It also matches
> `cpp/builder/`, and the build then fails with
> `fatal error: builder/llmBuilder.h: No such file or directory`.
> Anchor the exclude (`--exclude='/build-jp72-sm87/'`).

### 2. Configure

This is upstream's documented `JetPack 7.2 Orin` recipe, used verbatim:

```bash
mkdir -p build-jp72-sm87 && cd build-jp72-sm87
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DTRT_PACKAGE_DIR=/usr \
    -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64_linux_toolchain.cmake \
    -DEMBEDDED_TARGET=jetson-orin \
    -DCUDA_CTK_VERSION=13.2 \
    -DENABLE_CUTE_DSL=ALL
```

Expected, and observed, configure output:

```text
-- The CUDA compiler identification is NVIDIA 13.2.78
-- Found TensorRT: /usr/lib/aarch64-linux-gnu/libnvinfer.so
-- XQA Kernels: generating cubins for SM architectures: 87
-- CuTe DSL: extracting prebuilt from .../cutedsl_aarch64_sm_87_cuda13.tar.gz
-- CuTe DSL: arch=aarch64  artifact_tag=sm_87
             groups=[f16_moe;fmha;gdn;gemm;int4_fp16_gemm;ssd]
```

`EMBEDDED_TARGET=jetson-orin` makes `cmake/CuteDsl.cmake` infer
`CUTE_DSL_ARTIFACT_TAG=sm_87` automatically; do not pass it by hand.
Do not pass `-DCUDA_VERSION` — CMake reserves that name.

### 3. Build the core toolchain

```bash
make -j6
```

`-j6` rather than `-j$(nproc)` (8) leaves headroom on the shared device. The
build compiles ~200 XQA cubins for sm_87 first, then the core libraries.

Produces:

```text
libNvInfer_edgellm_plugin.so -> .so.1 -> .so.1.0   33 MB
examples/llm/llm_build                            405 KB
examples/llm/llm_inference                         21 MB
examples/llm/llm_bench                             20 MB
examples/multimodal/visual_build                  326 KB
examples/multimodal/audio_build                   327 KB
examples/multimodal/action_build                  322 KB
examples/omni/qwen3_tts_inference                  22 MB
```

### 4. Python environment (device side)

The device only needs the **runtime/server** dependencies. Do **not** run
`pip install -e ".[server]"` here: the base package pins `torch==2.13.0`,
which the OpenAI-compatible server never imports, and which would pull
gigabytes of CUDA wheels that can shadow the JetPack CUDA install.
Quantization and ONNX export run on an x86 host, per upstream's split.

```bash
python3 -m venv ~/.venvs/tensorrt-edge-llm
~/.venvs/tensorrt-edge-llm/bin/pip install --upgrade pip setuptools wheel
cd ~/workspace/TensorRT-Edge-LLM-gemma-sidecars
~/.venvs/tensorrt-edge-llm/bin/pip install -r requirements-server.txt
```

Installs cleanly on Python 3.12 aarch64: `fastapi 0.139.2`, `uvicorn 0.51.0`,
`pybind11 3.0.4`, `transformers 5.14.1`, `tokenizers 0.22.2`, `av 17.1.0`,
`numpy 2.2.6`, `jinja2 3.1.6`, `pyyaml 6.0.3`, `python-multipart 0.0.32`.
No torch, no CUDA wheels.

### 5. Python bindings for the OpenAI-compatible server

`BUILD_PYTHON_BINDINGS` defaults to `OFF`; the experimental server needs the
`_edgellm_runtime` module, so reconfigure the same build tree pointing at the
venv interpreter:

```bash
V=~/.venvs/tensorrt-edge-llm
PB=$($V/bin/python -c "import pybind11; print(pybind11.get_cmake_dir())")
cd ~/workspace/TensorRT-Edge-LLM-gemma-sidecars/build-jp72-sm87
cmake .. \
    -DBUILD_PYTHON_BINDINGS=ON \
    -DPython_EXECUTABLE=$V/bin/python \
    -DPython3_EXECUTABLE=$V/bin/python \
    -Dpybind11_DIR=$PB
make -j6 _edgellm_runtime
```

Produces `pybind/_edgellm_runtime.cpython-312-aarch64-linux-gnu.so` (38 MB).

`Python_EXECUTABLE` and `Python3_EXECUTABLE` must both be set: the root
`CMakeLists.txt` uses `find_package(Python3 ...)` while
`experimental/pybind/CMakeLists.txt` uses `find_package(Python 3.10 ...)`.
Without both, the bindings link against the system interpreter and the venv
cannot import them.

## Verification performed

```bash
B=~/workspace/TensorRT-Edge-LLM-gemma-sidecars/build-jp72-sm87

# 1. Builder CLIs run
$B/examples/llm/llm_build --help
$B/examples/multimodal/visual_build --help

# 2. Plugin has no unresolved dependencies and links the JP7.2 stack
ldd $B/libNvInfer_edgellm_plugin.so | grep -i "not found"   # (empty)
ldd $B/libNvInfer_edgellm_plugin.so | grep -E "nvinfer|cudart"
#   libcudart.so.13 => /usr/local/cuda/targets/sbsa-linux/lib/libcudart.so.13
#   libnvinfer.so.10 => /lib/aarch64-linux-gnu/libnvinfer.so.10

# 3. Plugin dlopens against the live driver
python3 -c "import ctypes; ctypes.CDLL('$B/libNvInfer_edgellm_plugin.so', \
    mode=ctypes.RTLD_GLOBAL); print('plugin dlopen OK')"

# 4. Server stack imports, with the bindings resolved
cd ~/workspace/TensorRT-Edge-LLM-gemma-sidecars
EDGELLM_PYBIND_DIR=$B/pybind \
EDGELLM_PLUGIN_PATH=$B/libNvInfer_edgellm_plugin.so \
~/.venvs/tensorrt-edge-llm/bin/python -c "
import sys; sys.path.insert(0, '.')
import experimental.server.engine, experimental.server.api_server
print('server stack OK')"
```

All four pass. `_edgellm_runtime` exposes `LLMBuilder`, `LLMBuilderConfig`,
`LLMRuntime`, `AudioBuilder`, `FormattedRequest`, `ImageData` and the rest of
the runtime surface.

## Runtime environment variables

```bash
export EDGELLM_PLUGIN_PATH=$B/libNvInfer_edgellm_plugin.so
export EDGELLM_PYBIND_DIR=$B/pybind
```

`experimental/server/engine.py` auto-discovers both if the build tree is in a
conventional location, but setting them explicitly is what was validated.

## Known constraints on this device

- Jetson Orin does not support FP8, MXFP8, FP4 or NVFP4 runtime precision.
  Use FP16, INT8 or INT4 checkpoints only. This is an upstream Orin platform
  constraint on both JP6.2 and JP7.2, not a JP7.2 regression.
- Export and quantization are x86-host steps. The device builds engines from
  ONNX; it does not run ModelOpt.
- The device is shared with a live voice assistant. At build time roughly
  11.8 GB of the 15.6 GB unified memory was already resident, leaving about
  3.7 GB available. Compiling is fine at that headroom; **engine building is
  memory-hungry and may need the `edge-*` services stopped first.** That is
  the main session's call, not this build's.
- `-j$(nproc)` saturates all 8 cores and audibly degrades live speech. `-j6`
  is the tested compromise.

## Addendum: upstream 0.10.1 (`e8b2952`)

Branch `feat/jp72-sm87-0.10.1` rebases the fork line onto TensorRT Edge-LLM
0.10.1. The recipe above still applies with these changes, verified on a
Jetson AGX Orin 32 GB (JetPack 7.2 / CUDA 13.2 / TensorRT 10.16.2):

1. **NVRTC is a build requirement.** 0.10.1 JIT-compiles the XQA decode
   kernels with NVRTC at engine-build time and `cmake/FindNVRTC.cmake` is fatal
   without `nvrtc.h` and `libnvrtc.so`, which JetPack does not install:

   ```bash
   sudo apt-get install -y cuda-nvrtc-dev-13-2   # 13.2.86-1, stock apt source
   ```

   `libNvInfer_edgellm_plugin.so` then links `libnvrtc.so.13` at runtime.

2. **Unit tests build into per-area binaries** (`unittests/unitTest*`) when
   configured with `-DBUILD_UNIT_TESTS=ON`; there is no single `unitTest`.

3. **Engines must be rebuilt.** `AttentionPlugin` now serialises its XQA
   kernels into the engine and `Int4GroupwiseGemmPluginV2` gained a
   serialised `max_lock_workspace_bytes`; an engine built by 0.10.0 loads
   (the version mismatch is a warning) and then fails in
   `pluginV3Runner.cpp::onShapeChange` on the first prefill. Re-run
   `scripts/jp72/build_engines.sh` (set `B`, `O` and `E` to your build tree,
   ONNX export and engine directory) against the existing ONNX export; the
   0.10.0 `--int8-embedding` ONNX builds unchanged (E4B: 269 s for
   `llm_build`, 8192/16384/1).

4. **Server launch changed.** The server no longer takes `--model` and
   `--multimodal-engine-dir`: pass the engine tree (the directory holding
   `llm/` and `visual/`) as the positional argument, enable context reuse with
   `--enable-context-reuse`, and allow `tool_choice=auto/required` with
   `--enable-auto-tool-choice`. Remote `http(s)` media is refused unless
   `--allow-remote-media` is given. The Gemma 4 tool parser is selected
   automatically from the engine's `config.json`. See
   `scripts/jp72/start_server.sh` (set `B`, `R`, `E` and `V` to your build tree,
   checkout, engines and venv).

5. **Python runtime dependencies** are `requirements-server.txt` plus the
   `server-tools` extra (`transformers`, `jinja2`) for tool chat templates; the
   venv from the 0.10.0 recipe already satisfies both.

## Addendum: upstream 0.11.0 (`95515c2`)

Branch `feat/jp72-sm87-0.11.0` rebases the fork line onto TensorRT Edge-LLM
0.11.0. The recipe above still applies with these changes, verified on a
Jetson AGX Orin 32 GB (JetPack 7.2 / CUDA 13.2 / TensorRT 10.16.2):

1. **Recursive submodules are mandatory.** XGrammar guided decoding is a new
   `3rdParty/xgrammar` submodule that is always built (there is no option to
   disable it), and `cmake/GuidedDecoding.cmake` stops configure unless its
   nested `3rdparty/dlpack` submodule is present. The `--recursive` flag in
   step 1 covers it. No new apt packages are needed; `cuda-nvrtc-dev-13-2`
   from the 0.10.1 addendum is still required. The C++ chat-template
   renderer vendors Inja under `3rdParty/inja` (not a submodule).

2. **CuTe DSL artifact.** Still the in-tree
   `kernelSrcs/cuteDSLPrebuilt/cutedsl_aarch64_sm_87_cuda13.tar.gz`, no
   download; 0.11.0 regenerated it (100 kernel variants, adds `layernorm`).
   `EMBEDDED_TARGET=jetson-orin` selects it as before.

3. **The ONNX export must be redone, not only the engines.** 0.11.0 changed
   the decoder interface to token-major ragged inputs (`positions`, rank-2
   `inputs_embeds`); `llm_build` refuses a 0.10.x ONNX directory with
   "Re-export the model". The runtime also refuses a 0.10.x engine three
   ways: `builder_config.ragged_backend` is required in `config.json`, the
   engine must expose `context_sequence_count_carrier`, and the serialised
   XQA JIT blob moved to version 2. Re-run the Stage 3 export in
   `docs/JP72-ARTIFACTS.md` with the 0.11.0 package on the x86 host (same
   command, `--int8-embedding`, about four minutes on CPU), stage `llm/` and
   `visual/` on the device, and build with `scripts/jp72/build_engines.sh`
   (E4B, 8192/16384/1: `llm_build` 128 s at 12.0 GiB peak RSS, `visual_build` 428 s; `llm.engine` 3,432,615,972 B, `visual.engine` 344,560,044 B). The export now
   writes `eos_token_id` as the union of `config.json` and
   `generation_config.json` (`[1, 106, 50]` for Gemma 4 E4B), so the
   `config.json` edit from the 0.10.1 addendum is no longer needed.

4. **Chat templates are rendered in C++.** The runtime loads
   `llm/chat_template.jinja` from the engine directory (the export writes it
   and `llm_build` copies it); `processed_chat_template.json` is ignored. The
   `server-tools` extra (`transformers`, `jinja2`) is no longer needed for
   tool requests and nothing is imported lazily on the first tool call.
   Required and forced `tool_choice` are stated in the system turn by the
   server because the Gemma 4 template ignores the `tool_choice` variable.

5. **Server flags.** `--context-cache-encoder-embedding-budget-bytes` bounds
   the ViT embedding cache (C++ default 256 MiB, 0 disables); the deployed
   value is 32 MiB. Guided decoding needs no flag: `response_format`
   (`json_object`, `json_schema`) or `guided_decoding` on the request.
   `--enable-in-flight-batching` exists but gains nothing at batch size 1.

6. **Python environment.** `requirements-server.txt` no longer lists
   `pybind11`; it moved to the `native-build` extra. On a fresh venv install
   it before step 5 (`pip install pybind11==3.0.4`), otherwise the
   `import pybind11` line there fails. The server modules moved as well, so
   check 4 under "Verification performed" imports
   `experimental.server.runtime.engine` and `experimental.server.api.app`
   instead of `experimental.server.engine` and
   `experimental.server.api_server`.

7. **Unit tests** gain `unittests/unitTestScheduler`; the INT8 sidecar tests
   are in `unitTestKernelsMisc` and the media-boundary reuse test in
   `unitTestContextCache`.

## Addendum: LoRA engines (opt-in)

`scripts/jp72/build_engines.sh` builds without LoRA inputs unless
`LORA_RANK` is set. `LORA_RANK=16` makes `llm_build` read
`$O/llm/lora_model.onnx` (Stage 3b of `JP72-ARTIFACTS.md`) with
`--maxLoraRank 16` and writes to a separate default engine directory
(`engines-int8-16384-lora16`). The script refuses a missing
`lora_model.onnx`, or one older than `model.onnx`. It runs `insert-lora`
itself only when `tensorrt-edgellm-insert-lora` is on `PATH`, which it is not
on the device (no onnx/torch).

After `llm_build` the script checks `llm/config.json`: `eos_token_id` must be
`[1, 106, 50]` and `builder_config.max_lora_rank` must equal `LORA_RANK`.
The 0.11.x export writes those stop tokens, so nothing is edited by hand.

`HW_COMPAT=same_compute_capability` passes `--hardware-compatibility` to both
builders, so an engine built on the AGX loads on the NX. The default `none`
targets the build GPU.

```bash
B=~/workspace/TensorRT-Edge-LLM/build O=<export with llm/lora_model.onnx> \
  LORA_RANK=16 HW_COMPAT=same_compute_capability scripts/jp72/build_engines.sh
```

A rank-16 engine decodes about 40 % slower than the rank-0 engine on every
request, with or without an adapter selected, and its context arena is
437 MiB larger. See `JP72-ENGINE-BENCH.md` §10. Keep production engines at
rank 0.

## Addendum: SM87 CuTe DSL artifact on the 0.12.1 line

The fork's SM87 artifact is the in-tree
`kernelSrcs/cuteDSLPrebuilt/cutedsl_aarch64_sm_87_cuda13.tar.gz` with its
`.sha256`; nothing is downloaded. It replaces upstream 0.12.1's tarball, which
has no group-32 (`_g32`) members, so Gemma 4 group-32 checkpoints would not
build against it.

| Item | Value |
|---|---|
| Tarball sha256 | `1d2e4ac4cf16a23a16cb99000ce134c9fd3fe8b8afe5406c88e8d2c4590bcd65` (carries a build date, so a regenerated tarball hashes differently) |
| `sm_87/libcutedsl_aarch64.a` | 7,020,970 B, sha256 `a775d8e12bddf2e08c01739f864f44e94568ab20236c03f967012f31575d7dda` (reproducible) |
| Members | 165: the 141 members of upstream 0.12.1's archive, of which 117 are byte-identical and the 24 INT4 GEMM and GEMV objects are regenerated without the run-time division, plus 24 `int4_fp16_gemm*_g32` objects |
| Generated from | this line's `kernelSrcs/` (`build_cutedsl.py --kernels ALL --gpu_arch sm_87 --arch aarch64 --cuda-version 13`), CuTe DSL 4.8.0, host CUDA 13.0.88 |

The `_g32` objects bake the group size (see
`kernelSrcs/int4_fp16_gemm_cutedsl/README.md`). The INT4 live-tile table
`cpp/plugins/int4GroupwiseGemmPluginV2/int4LiveTileTableSm87.inc` was measured
on the previous `_g32` objects and re-checked on these (same variants at
M 1 to 24); regenerate it when the artifact changes.

How a build picks it up: when `cpp/kernels/cuteDSLArtifact/aarch64/sm_87/metadata.json`
does not exist, CMake (`cmake/CuteDsl.cmake`) extracts the tarball there once.
An existing extraction is used as is, even if it came from another checkout or
an older tarball. After switching branches or pulling a new tarball, remove it
and configure again:

```bash
rm -rf cpp/kernels/cuteDSLArtifact/aarch64/sm_87
cmake -S . -B build ...   # prints "CuTe DSL: extracting prebuilt from ..."
```

Check the result: configure prints `CuTe DSL: group-32 INT4 W4A16 variants
found - CUTE_DSL_INT4_FP16_GEMM_G32_ENABLED set`, and
`ar t cpp/kernels/cuteDSLArtifact/aarch64/sm_87/libcutedsl_aarch64.a | grep -c _g32`
prints 24.
