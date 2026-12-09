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

import json

import pytest

from tensorrt_edgellm import config

_LAYER = "model.layers.0.self_attn"
_AWQ_KEYS = [
    f"{_LAYER}.{proj}.{tensor}" for proj in ("q_proj", "k_proj", "v_proj")
    for tensor in ("weight", "weight_scale", "pre_quant_scale")
]
_KV_SCALE_KEYS = [f"{_LAYER}.k_proj.k_scale", f"{_LAYER}.v_proj.v_scale"]


def _write_checkpoint(model_dir, keys, sidecar):
    weight_map = {key: "model.safetensors" for key in keys}
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}))
    awq = {"quant_algo": "W4A16_AWQ", "group_size": 32}
    if sidecar:
        quantization = dict(awq, exclude_modules=["lm_head"])
        (model_dir / "hf_quant_config.json").write_text(
            json.dumps({"quantization": quantization}))
        return {}
    return {"quantization_config": dict(awq, ignore=["lm_head"])}


@pytest.mark.parametrize("sidecar", (True, False),
                         ids=("hf_quant_config", "embedded"))
@pytest.mark.parametrize(
    ("keys", "expected"),
    ((_AWQ_KEYS + _KV_SCALE_KEYS, "fp8"), (_AWQ_KEYS, None)),
    ids=("kv_scales", "no_kv_scales"))
def test_int4_awq_checkpoint_kv_cache_quant_follows_kv_scales(
        tmp_path, sidecar, keys, expected):
    hf_config = _write_checkpoint(tmp_path, keys, sidecar)

    quant = config._parse_quant(str(tmp_path), hf_config)

    assert quant.quant_type == config.QUANT_INT4_AWQ_MODELOPT
    assert quant.group_size == 32
    assert quant.kv_cache_quant == expected


def test_int4_awq_visual_kv_scales_do_not_enable_llm_fp8_kv(tmp_path):
    visual_scale = f"model.{config.VISUAL_PREFIXES[0]}.blocks.0.attn.k_proj.k_scale"
    hf_config = _write_checkpoint(tmp_path,
                                  _AWQ_KEYS + [visual_scale],
                                  sidecar=True)

    quant = config._parse_quant(str(tmp_path), hf_config)

    assert quant.kv_cache_quant is None
