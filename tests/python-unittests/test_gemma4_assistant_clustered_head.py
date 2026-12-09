# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""The Gemma4 assistant clustered head equals the masked full-vocabulary head."""

import math

import torch
import torch.nn.functional as F

from tensorrt_edgellm.config import ModelConfig
from tensorrt_edgellm.models.gemma4.modeling_gemma4_assistant import \
    Gemma4AssistantMaskedEmbedder

_HIDDEN = 32
_VOCAB = 4096
_CENTROIDS = 64
_TOP_K = 8
_ROWS = 48
_MASK_VALUE = -65504.0
_ATOL = 5e-2


def _config(**overrides) -> ModelConfig:
    values = dict(
        model_type="gemma4_unified_assistant",
        hidden_size=_HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        head_dim=8,
        rms_norm_eps=1e-6,
        vocab_size=_VOCAB,
        rope_theta=10_000.0,
        max_position_embeddings=4096,
        default_attention_scale=1.0 / math.sqrt(8.0),
        use_ordered_embeddings=True,
        num_centroids=_CENTROIDS,
        centroid_intermediate_top_k=_TOP_K,
    )
    values.update(overrides)
    return ModelConfig(**values)


def _head(seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    head = Gemma4AssistantMaskedEmbedder(_config())
    head.token_ordering.copy_(torch.randperm(_VOCAB, generator=generator))
    with torch.no_grad():
        head.centroids.weight.copy_(
            torch.randn(_CENTROIDS, _HIDDEN, generator=generator))
    lm_head_weight = torch.randn(_VOCAB, _HIDDEN,
                                 generator=generator).to(torch.float16)
    head.prepare_for_export(lm_head_weight)
    head.to(torch.float16)
    hidden_states = torch.randn(_ROWS, _HIDDEN,
                                generator=generator).to(torch.float16)
    return head, lm_head_weight, hidden_states


def _masked_full_head(head, lm_head_weight, hidden_states):
    """Full-vocabulary logits, masked to the tokens of the best clusters."""
    full_logits = F.linear(hidden_states, lm_head_weight)
    _, top_k_indices = torch.topk(head.centroids(hidden_states),
                                  k=_TOP_K,
                                  dim=-1)
    token_to_centroid = torch.empty(_VOCAB, dtype=torch.long)
    token_to_centroid[head.token_ordering] = torch.arange(
        _CENTROIDS).repeat_interleave(_VOCAB // _CENTROIDS)
    selected = (token_to_centroid.view(
        1, _VOCAB, 1) == top_k_indices.unsqueeze(-2)).any(dim=-1)
    return torch.where(selected, full_logits,
                       torch.full_like(full_logits, _MASK_VALUE)), selected


def test_clustered_head_matches_masked_full_head():
    head, lm_head_weight, hidden_states = _head()
    expected, selected = _masked_full_head(head, lm_head_weight, hidden_states)

    logits = head(hidden_states)

    assert logits.shape == (_ROWS, _VOCAB)
    assert logits.dtype == torch.float16
    assert torch.equal(logits == _MASK_VALUE, ~selected)
    torch.testing.assert_close(logits, expected, rtol=0.0, atol=_ATOL)


def test_clustered_head_keeps_top_two_tokens():
    head, lm_head_weight, hidden_states = _head(seed=1)
    expected, _ = _masked_full_head(head, lm_head_weight, hidden_states)

    values, token_ids = torch.topk(head(hidden_states), k=2, dim=-1)
    expected_values, expected_ids = torch.topk(expected.float(), k=3, dim=-1)

    torch.testing.assert_close(values.float(),
                               expected_values[:, :2],
                               rtol=0.0,
                               atol=_ATOL)
    # A rank is decided only where its margin exceeds the FP16 rounding of
    # the two summation orders.
    decided = (expected_values[:, :2] - expected_values[:, 1:]) > 2 * _ATOL
    decided[:, 1] &= decided[:, 0]
    assert decided.float().mean() > 0.5
    assert torch.equal(token_ids[decided], expected_ids[:, :2][decided])


def test_candidates_are_the_selected_clusters_tokens():
    head, lm_head_weight, hidden_states = _head(seed=2)
    expected, selected = _masked_full_head(head, lm_head_weight, hidden_states)

    token_ids, logits = head.candidates(hidden_states)

    num_candidates = _TOP_K * (_VOCAB // _CENTROIDS)
    assert token_ids.shape == logits.shape == (_ROWS, num_candidates)
    assert token_ids.dtype == torch.long
    for row in range(_ROWS):
        assert torch.equal(token_ids[row].sort().values,
                           selected[row].nonzero().flatten())
    torch.testing.assert_close(logits,
                               expected.gather(-1, token_ids),
                               rtol=0.0,
                               atol=_ATOL)


def test_clustered_head_accepts_leading_batch_dimensions():
    head, lm_head_weight, hidden_states = _head(seed=3)
    expected, _ = _masked_full_head(head, lm_head_weight, hidden_states)

    logits = head(hidden_states.reshape(4, _ROWS // 4, _HIDDEN))

    torch.testing.assert_close(logits.reshape(_ROWS, _VOCAB),
                               expected,
                               rtol=0.0,
                               atol=_ATOL)


def _export_assistant(tmp_path, externalize_weights):
    import onnx

    from tensorrt_edgellm.models.gemma4.modeling_gemma4_assistant import \
        Gemma4AssistantForCausalLM
    from tensorrt_edgellm.onnx.export import _export_model

    # Sizes chosen so no other initializer has the clustered head's shape or
    # a [vocab, hidden] shape.
    config = _config(hidden_size=16,
                     backbone_hidden_size=24,
                     intermediate_size=40,
                     vocab_size=96,
                     num_centroids=12,
                     centroid_intermediate_top_k=3,
                     attention_layer_types=["full_attention"],
                     layer_types=["attention"],
                     sliding_window_size=16,
                     sliding_rope_config={
                         "rope_theta": 10_000.0,
                         "partial_rotary_factor": 1.0
                     },
                     full_rope_config={
                         "rope_theta": 10_000.0,
                         "partial_rotary_factor": 1.0
                     })
    model = Gemma4AssistantForCausalLM(config)
    generator = torch.Generator().manual_seed(4)
    model.masked_embedding.token_ordering.copy_(
        torch.randperm(config.vocab_size, generator=generator))
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(
            torch.randn(config.vocab_size,
                        config.hidden_size,
                        generator=generator))
    output = tmp_path / "model.onnx"
    manifest = _export_model(model,
                             str(output),
                             optimize=False,
                             externalize_weights=externalize_weights)
    graph = onnx.load(str(output), load_external_data=False).graph
    return model, manifest, graph


def test_externalized_lm_head_is_the_clustered_table(tmp_path):
    from safetensors.torch import load_file

    model, manifest, graph = _export_assistant(tmp_path, ["lm_head"])
    head = model.masked_embedding
    name = "_model.masked_embedding.cluster_head_weight"

    assert manifest == [{
        "file": "external_lm_head_weight.safetensors",
        "kind": "lm_head_weight",
        "tensors": [name],
    }]
    sidecar = load_file(str(tmp_path / "external_lm_head_weight.safetensors"))
    assert list(sidecar) == [name]
    assert sidecar[name].dtype == torch.float16
    assert torch.equal(sidecar[name], head.cluster_head_weight)
    assert torch.equal(
        sidecar[name].reshape(-1, head.hidden_size),
        model.model.embed_tokens.weight.detach()[head.token_ordering].to(
            torch.float16))

    assert name not in {init.name for init in graph.initializer}
    inputs = {tensor.name: tensor for tensor in graph.input}
    assert [dim.dim_value
            for dim in inputs[name].type.tensor_type.shape.dim] == [12, 8, 16]
    gathers = [node for node in graph.node if name in node.input]
    assert [node.op_type for node in gathers] == ["Gather"]


def test_lm_head_stays_an_initializer_without_externalization(tmp_path):
    _, manifest, graph = _export_assistant(tmp_path, None)
    name = "_model.masked_embedding.cluster_head_weight"

    assert not manifest
    assert name in {init.name for init in graph.initializer}
    assert name not in {tensor.name for tensor in graph.input}
