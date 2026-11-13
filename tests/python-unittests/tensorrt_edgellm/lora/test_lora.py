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
"""Dynamic-LoRA insertion contracts for token-major ONNX Gemm nodes and
the INT4 groupwise GEMM plugins."""

import json

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest
from onnx import helper, numpy_helper, reference

from tensorrt_edgellm.lora.lora import (_match_fp8_gemm, _match_fp16_gemm,
                                        _match_int4_gemm, _process_tensor_name,
                                        insert_lora_and_save)


def _gemm_graph(weight_name="_model.layers.0.mlp.up_proj.weight", **attrs):
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    weight = gs.Constant(weight_name,
                         values=np.zeros((32, 16), dtype=np.float16))
    output = gs.Variable("output", dtype=np.float16, shape=["tokens", 32])
    gemm_attrs = {"alpha": 1.0, "transA": 0, "transB": 1}
    gemm_attrs.update(attrs)
    node = gs.Node(op="Gemm",
                   name="node_Gemm_0",
                   attrs=gemm_attrs,
                   inputs=[hidden, weight],
                   outputs=[output])
    return gs.Graph(nodes=[node], inputs=[hidden], outputs=[output])


def _fp8_gemm_graph():
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    activation_scale = gs.Constant("activation_scale",
                                   values=np.array(1.0, dtype=np.float16))
    hidden_fp8 = gs.Variable("hidden_fp8", shape=["tokens", 16])
    hidden_dq = gs.Variable("hidden_dq",
                            dtype=np.float16,
                            shape=["tokens", 16])
    weight = gs.Constant("_model.layers.0.mlp.up_proj.weight",
                         values=np.zeros((32, 16), dtype=np.uint8))
    weight_scale = gs.Constant("weight_scale",
                               values=np.array(1.0, dtype=np.float16))
    weight_dq = gs.Variable("weight_dq", dtype=np.float16, shape=[32, 16])
    output = gs.Variable("output", dtype=np.float16, shape=["tokens", 32])
    nodes = [
        gs.Node(op="QuantizeLinear",
                attrs={"output_dtype": 17},
                inputs=[hidden, activation_scale],
                outputs=[hidden_fp8]),
        gs.Node(op="DequantizeLinear",
                inputs=[hidden_fp8, activation_scale],
                outputs=[hidden_dq]),
        gs.Node(op="DequantizeLinear",
                inputs=[weight, weight_scale],
                outputs=[weight_dq]),
        gs.Node(op="Gemm",
                name="node_Gemm_0",
                attrs={
                    "alpha": 1.0,
                    "transA": 0,
                    "transB": 1
                },
                inputs=[hidden_dq, weight_dq],
                outputs=[output]),
    ]
    return gs.Graph(nodes=nodes, inputs=[hidden], outputs=[output])


def test_fp16_gemm_match_preserves_transposed_weight_semantics():
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    weight = gs.Constant("_model.layers.0.mlp.up_proj.weight",
                         values=np.zeros((32, 16), dtype=np.float16))
    bias = gs.Constant("bias", values=np.zeros((32, ), dtype=np.float16))
    output = gs.Variable("output", dtype=np.float16, shape=["tokens", 32])
    node = gs.Node(op="Gemm",
                   name="node_Gemm_0",
                   attrs={
                       "alpha": 1.0,
                       "beta": 1.0,
                       "transA": 0,
                       "transB": 1
                   },
                   inputs=[hidden, weight, bias],
                   outputs=[output])
    graph = gs.Graph(nodes=[node], inputs=[hidden], outputs=[output])

    matches = _match_fp16_gemm(graph)

    assert len(matches) == 1
    assert matches[0].input is hidden
    assert matches[0].output is output
    assert matches[0].weight_shape == (16, 32)
    assert matches[0].name == "/layers/0/mlp/up_proj/MatMul"
    assert node.attrs == {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 1}


def test_fp8_gemm_match_supports_token_major_gemm_export():
    matches = _match_fp8_gemm(_fp8_gemm_graph())

    assert len(matches) == 1
    assert matches[0].input.name == "hidden"
    assert matches[0].output.name == "output"
    assert matches[0].weight_shape == (16, 32)
    assert matches[0].name == "/layers/0/mlp/up_proj/MatMul"


def test_insert_lora_rejects_graph_without_eligible_linear(tmp_path):
    value = onnx.helper.make_tensor_value_info("value",
                                               onnx.TensorProto.FLOAT16,
                                               ["tokens", 16])
    output = onnx.helper.make_tensor_value_info("output",
                                                onnx.TensorProto.FLOAT16,
                                                ["tokens", 16])
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["value"], ["output"])],
        "no-linear", [value], [output])
    onnx.save(onnx.helper.make_model(graph), tmp_path / "model.onnx")

    with pytest.raises(ValueError, match="no eligible linear layers"):
        insert_lora_and_save(str(tmp_path))


def test_fp16_gemm_match_skips_scaled_base_output():
    assert _match_fp16_gemm(_gemm_graph(alpha=0.5)) == []


def test_fp16_gemm_match_skips_noncanonical_weight_initializer():
    assert _match_fp16_gemm(_gemm_graph(weight_name="weight")) == []


def _matmul_graph(weight_name, node_name="node_linear"):
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    weight = gs.Constant(weight_name,
                         values=np.zeros((16, 32), dtype=np.float16))
    output = gs.Variable("logits", dtype=np.float16, shape=["tokens", 32])
    node = gs.Node(op="MatMul",
                   name=node_name,
                   inputs=[hidden, weight],
                   outputs=[output])
    return gs.Graph(nodes=[node], inputs=[hidden], outputs=[output])


def test_fp16_matmul_match_uses_weight_initializer_stem():
    matches = _match_fp16_gemm(
        _matmul_graph("_model.layers.0.mlp.up_proj.weight", "node_MatMul_3"))

    assert len(matches) == 1
    assert matches[0].name == "/layers/0/mlp/up_proj/MatMul"
    assert matches[0].weight_shape == (16, 32)


def test_fp16_matmul_with_anonymous_weight_gets_no_lora_inputs(tmp_path):
    """The dynamo exporter emits a tied lm_head as ``MatMul(x, val_N)`` named
    ``node_linear``; a node-name stem would bypass the lm_head filter."""
    graph = _matmul_graph("val_2631")

    assert _match_fp16_gemm(graph) == []

    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")
    with pytest.raises(ValueError, match="no eligible linear layers"):
        insert_lora_and_save(str(tmp_path))
    assert not (tmp_path / "lora_model.onnx").exists()


def test_fp16_matmul_named_lm_head_is_excluded(tmp_path):
    graph = _matmul_graph("_model.lm_head.weight")
    assert [match.name
            for match in _match_fp16_gemm(graph)] == ["/lm_head/MatMul"]
    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")

    with pytest.raises(ValueError, match="no eligible linear layers"):
        insert_lora_and_save(str(tmp_path))


def test_canonical_lm_head_is_excluded_actionably(tmp_path):
    graph = _gemm_graph(weight_name="_model.lm_head.weight")
    assert [match.name
            for match in _match_fp16_gemm(graph)] == ["/lm_head/MatMul"]
    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")

    with pytest.raises(ValueError, match="no eligible linear layers"):
        insert_lora_and_save(str(tmp_path))


@pytest.mark.parametrize("graph", [
    _gemm_graph(alpha=0.5),
    _gemm_graph(weight_name="weight"),
])
def test_insert_lora_rejects_when_every_gemm_is_skipped(tmp_path, graph):
    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")

    with pytest.raises(ValueError, match="no eligible linear layers"):
        insert_lora_and_save(str(tmp_path))


_INT4_STEM = "model.layers.0.self_attn.q_proj"
_INT4_GEMM_NAME = "/model/layers/0/self_attn/q_proj/MatMul"


def _int4_plugin(activation, with_output_scale=False):
    """``Int4GroupwiseGemmPluginV2`` consuming ``activation`` with the Gemma 4
    q_proj geometry scaled down to k=16, n=32. With ``with_output_scale`` the
    GEMM output feeds an architectural ``hidden_size**-0.5`` Mul the way the
    PLE model projection does."""
    weight = gs.Constant(f"_model.{_INT4_STEM}.weight",
                         values=np.zeros((16, 4), dtype=np.int8))
    weight_scale = gs.Constant(f"_model.{_INT4_STEM}.weight_scale",
                               values=np.ones((1, 32), dtype=np.float16))
    gemm_out = gs.Variable("gemm_out", dtype=np.float16, shape=["tokens", 32])
    plugin = gs.Node(op="Int4GroupwiseGemmPluginV2",
                     name="node_int4_gemm",
                     attrs={
                         "gemm_k": 16,
                         "gemm_n": 32,
                         "group_size": 128
                     },
                     inputs=[activation, weight, weight_scale],
                     outputs=[gemm_out])
    if not with_output_scale:
        # Real exports never end on a GEMM; mirror down_proj's trailing Cast.
        casted = gs.Variable("casted", dtype=np.float16, shape=["tokens", 32])
        cast = gs.Node(op="Cast",
                       name="node_output_cast",
                       attrs={"to": 10},
                       inputs=[gemm_out],
                       outputs=[casted])
        return [plugin, cast], casted
    out_scale = gs.Constant("_to_copy",
                            values=np.array(16**-0.5, dtype=np.float16))
    scaled = gs.Variable("scaled", dtype=np.float16, shape=["tokens", 32])
    mul = gs.Node(op="Mul",
                  name="node_output_scale",
                  inputs=[gemm_out, out_scale],
                  outputs=[scaled])
    return [plugin, mul], scaled


def _int4_awq_graph(scale_first=False,
                    scale_name=f"_model.{_INT4_STEM}.pre_quant_scale",
                    with_output_scale=False):
    """Checkpoint-based ModelOpt AWQ export: ``Mul(x, pre_quant_scale)`` feeds
    the plugin, with non-uniform per-channel scales."""
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    scale = gs.Constant(scale_name,
                        values=np.linspace(0.4, 2.5, 16, dtype=np.float16))
    smoothed = gs.Variable("smoothed", dtype=np.float16, shape=["tokens", 16])
    mul = gs.Node(op="Mul",
                  name="node_mul",
                  inputs=[scale, hidden] if scale_first else [hidden, scale],
                  outputs=[smoothed])
    nodes, output = _int4_plugin(smoothed, with_output_scale)
    return gs.Graph(nodes=[mul] + nodes, inputs=[hidden], outputs=[output])


def _int4_legacy_awq_graph():
    """Legacy ModelOpt-traced export: ``Mul`` named after the input quantizer
    followed by a ``Cast``."""
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    scale = gs.Constant("smooth", values=np.full((16, ), 2.0, np.float32))
    smoothed = gs.Variable("/layers/0/self_attn/q_proj/input_quantizer/Mul",
                           dtype=np.float32,
                           shape=["tokens", 16])
    casted = gs.Variable("casted", dtype=np.float16, shape=["tokens", 16])
    nodes = [
        gs.Node(op="Mul", inputs=[hidden, scale], outputs=[smoothed]),
        gs.Node(op="Cast",
                attrs={"to": 10},
                inputs=[smoothed],
                outputs=[casted]),
    ]
    plugin_nodes, output = _int4_plugin(casted)
    return gs.Graph(nodes=nodes + plugin_nodes,
                    inputs=[hidden],
                    outputs=[output])


def _int4_cast_over_mul_graph(scale_name):
    """``Cast(Mul(x, constant))`` feeding the plugin, where the ``Mul`` output
    carries no quantizer name (an FP32 RMSNorm weight multiply, for one)."""
    hidden = gs.Variable("hidden", dtype=np.float32, shape=["tokens", 16])
    scale = gs.Constant(scale_name, values=np.full((16, ), 2.0, np.float32))
    normed = gs.Variable("normed", dtype=np.float32, shape=["tokens", 16])
    casted = gs.Variable("casted", dtype=np.float16, shape=["tokens", 16])
    nodes = [
        gs.Node(op="Mul", inputs=[hidden, scale], outputs=[normed]),
        gs.Node(op="Cast", attrs={"to": 10}, inputs=[normed],
                outputs=[casted]),
    ]
    plugin_nodes, output = _int4_plugin(casted)
    return gs.Graph(nodes=nodes + plugin_nodes,
                    inputs=[hidden],
                    outputs=[output])


def _int4_graph_input_graph():
    """``per_layer_model_projection`` style: the plugin reads a graph input."""
    hidden = gs.Variable("inputs_embeds",
                         dtype=np.float16,
                         shape=["tokens", 16])
    nodes, output = _int4_plugin(hidden)
    return gs.Graph(nodes=nodes, inputs=[hidden], outputs=[output])


def _int4_unsmoothed_product_graph():
    """GPTQ-style export: the plugin is fed by a ``Mul`` of two activations
    (gate * up) with no scaling constant."""
    gate = gs.Variable("gate", dtype=np.float16, shape=["tokens", 16])
    up = gs.Variable("up", dtype=np.float16, shape=["tokens", 16])
    product = gs.Variable("product", dtype=np.float16, shape=["tokens", 16])
    mul = gs.Node(op="Mul", inputs=[gate, up], outputs=[product])
    nodes, output = _int4_plugin(product)
    return gs.Graph(nodes=[mul] + nodes, inputs=[gate, up], outputs=[output])


def _lora_nodes(onnx_dir):
    graph = gs.import_onnx(onnx.load(onnx_dir / "lora_model.onnx"))
    return graph, {node.name: node for node in graph.nodes}


@pytest.mark.parametrize("scale_first", [False, True])
def test_int4_awq_lora_branch_reads_the_unsmoothed_activation(
        tmp_path, scale_first):
    graph = _int4_awq_graph(scale_first=scale_first)

    matches = _match_int4_gemm(graph)

    assert len(matches) == 1
    assert matches[0].input.name == "hidden"
    assert matches[0].name == _INT4_GEMM_NAME
    assert matches[0].weight_shape == (16, 32)

    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")
    insert_lora_and_save(str(tmp_path))
    lora_graph, nodes = _lora_nodes(tmp_path)

    assert [inp.name for inp in lora_graph.inputs] == [
        "hidden", f"{_INT4_STEM}.lora_A.weight", f"{_INT4_STEM}.lora_B.weight"
    ]
    assert nodes[f"{_INT4_GEMM_NAME}/lora_matmul_A"].inputs[0].name == "hidden"
    assert nodes["node_mul"].inputs[0 if not scale_first else 1].name == \
        "hidden"
    assert nodes["node_int4_gemm"].inputs[0].name == "smoothed"
    add = nodes[f"{_INT4_GEMM_NAME}/lora_add"]
    assert add.inputs[0].name == "gemm_out"
    assert nodes["node_output_cast"].inputs[0].name == \
        f"{_INT4_GEMM_NAME}/lora_add_output"


def test_int4_legacy_awq_lora_branch_reads_the_unsmoothed_activation():
    matches = _match_int4_gemm(_int4_legacy_awq_graph())

    assert len(matches) == 1
    assert matches[0].input.name == "hidden"


def test_int4_graph_input_activation_is_used_directly(tmp_path):
    graph = _int4_graph_input_graph()

    matches = _match_int4_gemm(graph)

    assert len(matches) == 1
    assert matches[0].input.name == "inputs_embeds"

    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")
    insert_lora_and_save(str(tmp_path))
    _, nodes = _lora_nodes(tmp_path)

    assert nodes[f"{_INT4_GEMM_NAME}/lora_matmul_A"].inputs[0].name == \
        "inputs_embeds"


def test_int4_unsmoothed_product_activation_is_used_directly():
    matches = _match_int4_gemm(_int4_unsmoothed_product_graph())

    assert len(matches) == 1
    assert matches[0].input.name == "product"


_NORM_WEIGHT = "model.layers.0.input_layernorm.weight"


def test_int4_architectural_mul_activation_is_used_directly(tmp_path):
    graph = _int4_awq_graph(scale_name=_NORM_WEIGHT)

    matches = _match_int4_gemm(graph)

    assert len(matches) == 1
    assert matches[0].input.name == "smoothed"

    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")
    insert_lora_and_save(str(tmp_path))
    _, nodes = _lora_nodes(tmp_path)

    assert nodes[f"{_INT4_GEMM_NAME}/lora_matmul_A"].inputs[0].name == \
        "smoothed"


def test_int4_cast_over_architectural_mul_is_used_directly():
    matches = _match_int4_gemm(_int4_cast_over_mul_graph(_NORM_WEIGHT))

    assert len(matches) == 1
    assert matches[0].input.name == "casted"


@pytest.mark.parametrize("scale_name", [
    f"_model.{_INT4_STEM}.input_quantizer._pre_quant_scale",
    f"_model.{_INT4_STEM}.pre_quant_scale_folded",
    "smooth_scale",
])
def test_int4_unrecognized_scaling_mul_is_rejected(scale_name):
    with pytest.raises(ValueError, match="pre_quant_scale"):
        _match_int4_gemm(_int4_awq_graph(scale_name=scale_name))


def test_int4_cast_over_unrecognized_scaling_mul_is_rejected():
    graph = _int4_cast_over_mul_graph(f"_model.{_INT4_STEM}.pre_quant_scale")

    with pytest.raises(ValueError, match="unrecognized scaling Mul"):
        _match_int4_gemm(graph)


def test_int4_lora_add_precedes_architectural_output_scale(tmp_path):
    graph = _int4_awq_graph(with_output_scale=True)
    onnx.save(gs.export_onnx(graph), tmp_path / "model.onnx")

    insert_lora_and_save(str(tmp_path))
    _, nodes = _lora_nodes(tmp_path)

    add = nodes[f"{_INT4_GEMM_NAME}/lora_add"]
    assert add.inputs[0].name == "gemm_out"
    assert nodes["node_output_scale"].inputs[0].name == \
        f"{_INT4_GEMM_NAME}/lora_add_output"


@pytest.mark.parametrize("key", [
    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
    "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight",
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
    "base_model.model.vlm.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
])
def test_adapter_names_match_exported_llm_bindings(key):
    """VLM adapter keys map onto the exported text decoder's LoRA bindings."""
    assert (_process_tensor_name(key) ==
            "model.layers.0.self_attn.q_proj.lora_A.weight")


def _save_scoped_matmul(onnx_dir, scopes, k, n, config=None):
    """Write one FP16 MatMul as the dynamo exporter emits it: the weight is an
    anonymous folded constant and the module path lives only in node metadata
    (``scopes`` runs from the outermost module to the linear op)."""
    hidden = helper.make_tensor_value_info("hidden", onnx.TensorProto.FLOAT16,
                                           ["tokens", k])
    output = helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT16,
                                           ["tokens", n])
    weight = numpy_helper.from_array(np.zeros((k, n), dtype=np.float16),
                                     "val_0")
    node = helper.make_node("MatMul", ["hidden", "val_0"], ["linear_0"],
                            name="node_linear_0")
    node.metadata_props.add(key="pkg.torch.onnx.name_scopes",
                            value=repr(["", *scopes, "linear_0"]))
    consumer = helper.make_node("Identity", ["linear_0"], ["output"])
    graph = helper.make_graph([node, consumer],
                              "scoped", [hidden], [output],
                              initializer=[weight])
    onnx.save(helper.make_model(graph), onnx_dir / "model.onnx")
    if config is not None:
        (onnx_dir / "config.json").write_text(json.dumps(config))


def test_fp16_matmul_lora_bindings_use_exporter_module_scope(tmp_path):
    """An FP16 MatMul's LoRA inputs carry its innermost module path, which
    adapters use."""
    _save_scoped_matmul(
        tmp_path,
        ["_model.model.layers.0.mlp", "_model.model.layers.0.mlp.gate_proj"],
        16, 32)

    insert_lora_and_save(str(tmp_path))

    model = onnx.load(tmp_path / "lora_model.onnx")
    stem = "model.layers.0.mlp.gate_proj"
    assert {i.name
            for i in model.graph.input if "lora" in i.name
            } == {f"{stem}.lora_A.weight", f"{stem}.lora_B.weight"}


def test_fused_qkv_lora_binds_each_projection_in_fused_order(tmp_path):
    """A fused QKV GEMM exposes q/k/v adapter inputs whose deltas land on the
    Q, K and V slices of the fused output, in that order."""
    _save_scoped_matmul(tmp_path,
                        ["_model.model.layers.0.self_attn.qkv_proj_fused"],
                        8,
                        16,
                        config={
                            "num_attention_heads": 2,
                            "num_key_value_heads": 1,
                            "head_dim": 4,
                        })

    insert_lora_and_save(str(tmp_path))

    attn = "model.layers.0.self_attn"
    feeds = {"hidden": np.ones((1, 8), dtype=np.float16)}
    for scale, (proj, width) in enumerate(
        (("q_proj", 8), ("k_proj", 4), ("v_proj", 4)), start=1):
        feeds[f"{attn}.{proj}.lora_A.weight"] = np.ones((8, 1),
                                                        dtype=np.float16)
        feeds[f"{attn}.{proj}.lora_B.weight"] = np.full((1, width),
                                                        scale,
                                                        dtype=np.float16)
    model = onnx.load(tmp_path / "lora_model.onnx")
    (output, ) = reference.ReferenceEvaluator(model).run(None, feeds)
    np.testing.assert_array_equal(
        output[0],
        np.concatenate([np.full(8, 8.0),
                        np.full(4, 16.0),
                        np.full(4, 24.0)]).astype(np.float16))


@pytest.mark.parametrize("config", [
    None, {
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2
    }
])
def test_fused_qkv_lora_rejects_unresolvable_qkv_widths(tmp_path, config):
    """Fused QKV insertion fails loudly when config.json Q/K/V widths are absent
    or do not sum to the fused output width."""
    _save_scoped_matmul(tmp_path,
                        ["_model.model.layers.0.self_attn.qkv_proj_fused"],
                        8,
                        16,
                        config=config)
    with pytest.raises(ValueError, match="fused QKV"):
        insert_lora_and_save(str(tmp_path))


_THREE_STEMS = ("model.layers.0.self_attn.q_proj", "model.layers.0.mlp.up_proj",
                "model.layers.0.per_layer_projection")


def _three_gemm_model(onnx_dir):
    """Three chained FP16 MatMuls whose weights carry real Gemma 4 stems."""
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 16])
    nodes, current = [], hidden
    for index, stem in enumerate(_THREE_STEMS):
        weight = gs.Constant(f"_model.{stem}.weight",
                             values=np.zeros((16, 16), dtype=np.float16))
        output = gs.Variable(f"out_{index}",
                             dtype=np.float16,
                             shape=["tokens", 16])
        nodes.append(
            gs.Node(op="MatMul",
                    name=f"node_MatMul_{index}",
                    inputs=[current, weight],
                    outputs=[output]))
        current = output
    graph = gs.Graph(nodes=nodes, inputs=[hidden], outputs=[current])
    onnx.save(gs.export_onnx(graph), onnx_dir / "model.onnx")


def _lora_input_stems(onnx_dir):
    model = onnx.load(onnx_dir / "lora_model.onnx")
    stems = {
        graph_input.name.rsplit(".lora_", 1)[0]
        for graph_input in model.graph.input if ".lora_" in graph_input.name
    }
    props = {prop.key: prop.value for prop in model.metadata_props}
    return stems, props


def test_lora_targets_select_attention_and_mlp_only(tmp_path):
    _three_gemm_model(tmp_path)

    insert_lora_and_save(str(tmp_path), lora_targets=("mlp", "self_attn"))

    stems, props = _lora_input_stems(tmp_path)
    assert stems == {
        "model.layers.0.self_attn.q_proj", "model.layers.0.mlp.up_proj"
    }
    assert props["edgellm_lora_targets"] == "mlp,self_attn"


def test_no_lora_targets_inserts_every_eligible_gemm(tmp_path):
    _three_gemm_model(tmp_path)

    insert_lora_and_save(str(tmp_path))

    stems, props = _lora_input_stems(tmp_path)
    assert stems == set(_THREE_STEMS)
    assert props["edgellm_lora_targets"] == "all"


def test_lora_target_matching_nothing_is_refused_before_writing(tmp_path):
    _three_gemm_model(tmp_path)

    with pytest.raises(ValueError, match="attention"):
        insert_lora_and_save(str(tmp_path),
                             lora_targets=("attention", "self_attn"))
    assert not (tmp_path / "lora_model.onnx").exists()


def test_insert_lora_cli_passes_targets(tmp_path):
    from tensorrt_edgellm.scripts.insert_lora import main
    _three_gemm_model(tmp_path)

    main(["--onnx-dir", str(tmp_path), "--lora-targets", "mlp"])

    stems, _ = _lora_input_stems(tmp_path)
    assert stems == {"model.layers.0.mlp.up_proj"}


@pytest.mark.parametrize("value,expected", [
    (" mlp, self_attn ,mlp", ("mlp", "self_attn")),
    (None, None),
    ("", None),
])
def test_parse_lora_targets(value, expected):
    from tensorrt_edgellm.lora_targets import parse_lora_targets
    assert parse_lora_targets(value) == expected


@pytest.mark.parametrize("value", ["q_proj;k_proj", ",", "mlp..up"])
def test_parse_lora_targets_rejects_malformed_values(value):
    from tensorrt_edgellm.lora_targets import parse_lora_targets
    with pytest.raises(ValueError):
        parse_lora_targets(value)


@pytest.mark.parametrize("target,selected", [
    ("self_attn", True),
    ("q_proj", True),
    ("layers.0.self_attn", True),
    ("proj", False),
    ("layers.3.mlp", False),
])
def test_stem_matches_whole_segments(target, selected):
    from tensorrt_edgellm.lora_targets import stem_matches_targets
    assert stem_matches_targets("model.layers.0.self_attn.q_proj",
                                (target, )) is selected


def _mxfp8_dynamo_model(onnx_dir, stem="model.layers.0.mlp.up_proj"):
    """One MXFP8 linear as the dynamo exporter emits it: activation
    DynamicQuantize -> Dequantize, weight Dequantize -> Transpose, and a MatMul
    named ``node_MatMul_3`` that carries no module path."""
    hidden = gs.Variable("hidden", dtype=np.float16, shape=["tokens", 32])
    x_f8 = gs.Variable("x_f8", dtype=np.uint8, shape=["tokens", 32])
    x_scale = gs.Variable("x_scale", dtype=np.uint8, shape=["tokens", 1])
    x_dq = gs.Variable("x_dq", dtype=np.float16, shape=["tokens", 32])
    weight = gs.Constant(f"_model.{stem}.weight",
                         values=np.zeros((64, 32), dtype=np.uint8))
    weight_scale = gs.Constant("weight_scale",
                               values=np.zeros((64, 1), dtype=np.uint8))
    w_dq = gs.Variable("w_dq", dtype=np.float16, shape=[64, 32])
    w_t = gs.Variable("w_t", dtype=np.float16, shape=[32, 64])
    output = gs.Variable("output", dtype=np.float16, shape=["tokens", 64])
    nodes = [
        gs.Node(op="TRT_MXFP8DynamicQuantize",
                name="node_TRT_MXFP8DynamicQuantize_0",
                inputs=[hidden],
                outputs=[x_f8, x_scale]),
        gs.Node(op="TRT_MXFP8DequantizeLinear",
                name="node_TRT_MXFP8DequantizeLinear_1",
                inputs=[x_f8, x_scale],
                outputs=[x_dq]),
        gs.Node(op="TRT_MXFP8DequantizeLinear",
                name="node_TRT_MXFP8DequantizeLinear_2",
                inputs=[weight, weight_scale],
                outputs=[w_dq]),
        gs.Node(op="Transpose",
                name="node_Transpose_2",
                attrs={"perm": [1, 0]},
                inputs=[w_dq],
                outputs=[w_t]),
        gs.Node(op="MatMul",
                name="node_MatMul_3",
                inputs=[x_dq, w_t],
                outputs=[output]),
    ]
    graph = gs.Graph(nodes=nodes, inputs=[hidden], outputs=[output])
    onnx.save(gs.export_onnx(graph), onnx_dir / "model.onnx")


def test_mxfp8_lora_inputs_are_named_after_the_weight_module(tmp_path):
    _mxfp8_dynamo_model(tmp_path)

    insert_lora_and_save(str(tmp_path))

    stems, _ = _lora_input_stems(tmp_path)
    assert stems == {"model.layers.0.mlp.up_proj"}


def test_mxfp8_lora_targets_select_by_module(tmp_path):
    _mxfp8_dynamo_model(tmp_path)

    insert_lora_and_save(str(tmp_path), lora_targets=("mlp", ))

    stems, _ = _lora_input_stems(tmp_path)
    assert stems == {"model.layers.0.mlp.up_proj"}
