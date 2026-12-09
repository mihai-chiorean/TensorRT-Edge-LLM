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
"""File contracts for one checkpoint-direct engine bundle."""

import enum
import json
import os
from dataclasses import dataclass
from typing import Optional


class EngineType(enum.Enum):
    LLM = "llm"
    SPEC_DECODE = "spec_decode"
    UNKNOWN = "unknown"


ONNX_MODEL_FILE = "model.onnx"
LLM_ENGINE_FILE = "llm.engine"
DLLM_ENGINE_FILE = "dllm.engine"
VISUAL_ENGINE_FILE = "visual.engine"
AUDIO_ENGINE_FILE = "audio_encoder.engine"
CODE2WAV_ENGINE_FILE = "code2wav.engine"
SPEC_BASE_ENGINE_FILE = "spec_base.engine"
SPEC_DRAFT_ENGINE_FILE = "spec_draft.engine"
LLM_CONFIG_FILE = "config.json"
SPEC_BASE_CONFIG_FILE = "base_config.json"
SPEC_DRAFT_CONFIG_FILE = "draft_config.json"


@dataclass(frozen=True)
class BundleLayout:
    """Model components discovered in one checkpoint-direct bundle."""

    root: str
    engine_type: EngineType
    #: Directory holding the LLM engine and its runtime config. Equal to
    #: ``root`` for builder bundles; ``root/llm`` for an exported engine tree.
    llm_dir: str = ""
    visual_dir: Optional[str] = None
    audio_dir: Optional[str] = None
    talker_dir: Optional[str] = None
    code_predictor_dir: Optional[str] = None
    code2wav_dir: Optional[str] = None
    audio_model_type: str = ""

    @property
    def engine_dir(self) -> str:
        """Directory passed to the native runtime as the LLM engine dir."""
        return self.llm_dir or self.root

    @property
    def media_dir(self) -> str:
        """Bundle root expected by the composable multimodal runtime."""
        return self.root if self.visual_dir or self.audio_dir else ""

    @property
    def has_speech(self) -> bool:
        return all(
            (self.talker_dir, self.code_predictor_dir, self.code2wav_dir))

    @property
    def has_transcription(self) -> bool:
        return bool(self.audio_dir and "asr" in self.audio_model_type.lower())


def runtime_config_path(engine_dir: str) -> str:
    """Return the runtime config of an LLM engine directory.

    A speculative engine directory has no ``config.json``; its base engine
    config describes the served model.
    """
    path = os.path.join(engine_dir, LLM_CONFIG_FILE)
    if os.path.isfile(path):
        return path
    base_path = os.path.join(engine_dir, SPEC_BASE_CONFIG_FILE)
    return base_path if os.path.isfile(base_path) else path


def is_onnx_dir(path: str) -> bool:
    """Return whether ``path`` is an ONNX export directory."""
    return os.path.isfile(os.path.join(path, ONNX_MODEL_FILE))


def validate_llm_engine_dir(engine_dir: str) -> bool:
    return any(
        os.path.isfile(os.path.join(engine_dir, filename))
        for filename in (LLM_ENGINE_FILE, DLLM_ENGINE_FILE))


def validate_spec_decode_engine_dir(engine_dir: str) -> bool:
    return all(
        os.path.isfile(os.path.join(engine_dir, name))
        for name in (SPEC_BASE_ENGINE_FILE, SPEC_DRAFT_ENGINE_FILE))


def detect_engine_type(engine_dir: str) -> EngineType:
    if validate_spec_decode_engine_dir(engine_dir):
        return EngineType.SPEC_DECODE
    if validate_llm_engine_dir(engine_dir):
        return EngineType.LLM
    return EngineType.UNKNOWN


def classify_model_source(path: str) -> str:
    """Classify a CLI model argument without inspecting checkpoint metadata."""
    if os.path.isdir(path):
        if detect_engine_type(path) != EngineType.UNKNOWN:
            return "engine_dir"
        if is_onnx_dir(path):
            return "onnx_dir"
    return "model"


def is_prebuilt_engine_tree(path: str) -> bool:
    """Whether ``path`` holds built LLM engines, at its root or under llm/."""
    if not os.path.isdir(path):
        return False
    return any(
        detect_engine_type(directory) != EngineType.UNKNOWN
        for directory in (path, os.path.join(path, "llm")))


def scheduling_batch_size(model: str, requested: int) -> Optional[int]:
    """Batch size to check in-flight batching options against before startup.

    A pre-built tree is checked against the batch size it was compiled for
    (None when its config does not record one, which leaves the check to the
    engine's startup); anything else against ``requested``, the size it will
    be built for.
    """
    for directory in (model, os.path.join(model, "llm")):
        if not os.path.isdir(directory) or detect_engine_type(
                directory) == EngineType.UNKNOWN:
            continue
        try:
            with open(runtime_config_path(directory)) as f:
                value = json.load(f).get("builder_config",
                                         {}).get("max_batch_size")
        except (OSError, ValueError, AttributeError):
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value
    return requested


def _component_dir(root: str, name: str, engine_file: str) -> Optional[str]:
    path = os.path.join(root, name)
    return path if os.path.isfile(os.path.join(path, engine_file)) else None


def _model_type(component_dir: Optional[str]) -> str:
    if component_dir is None:
        return ""
    try:
        with open(os.path.join(component_dir, "config.json"),
                  encoding="utf-8") as file:
            config = json.load(file)
        return str(config.get("model_type", ""))
    except (OSError, ValueError):
        return ""


def inspect_bundle(bundle_dir: str) -> BundleLayout:
    """Inspect a bundle once and return its immutable component contract.

    Two layouts are recognised: the builder bundle with ``llm.engine`` at the
    root, and the ``llm_build``/``visual_build`` export tree with the LLM
    engine under ``llm/`` next to ``visual/``.
    """
    root = os.path.abspath(bundle_dir)
    engine_type = detect_engine_type(root)
    llm_dir = ""
    if engine_type == EngineType.UNKNOWN:
        nested = os.path.join(root, "llm")
        engine_type = detect_engine_type(nested)
        if engine_type != EngineType.UNKNOWN:
            llm_dir = nested
    visual_dir = _component_dir(root, "visual", VISUAL_ENGINE_FILE)
    audio_dir = _component_dir(root, "audio", AUDIO_ENGINE_FILE)
    return BundleLayout(
        root=root,
        engine_type=engine_type,
        llm_dir=llm_dir,
        visual_dir=visual_dir,
        audio_dir=audio_dir,
        talker_dir=_component_dir(root, "talker", LLM_ENGINE_FILE),
        code_predictor_dir=_component_dir(root, "code_predictor",
                                          LLM_ENGINE_FILE),
        code2wav_dir=_component_dir(root, "code2wav", CODE2WAV_ENGINE_FILE),
        audio_model_type=_model_type(audio_dir),
    )
