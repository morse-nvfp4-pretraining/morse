"""Unit tests for model specifications, parameter counts, and HF weight mapping."""
from __future__ import annotations

import pytest
import torch

from morse_nvfp4.models import (
    TRAINING_MODELS,
    check_bf16_last_layers,
    get_spec,
    hf_config,
    map_native_to_hf,
)


@pytest.mark.parametrize(
    ("name", "expected_params", "expected_layers"),
    [
        ("qwen3.5-0.8b", 752_393_024, 24),
        ("llama3.2-1b", 1_235_814_400, 16),
        ("gemma3-1b", 999_885_952, 26),
    ],
)
def test_model_parameter_counts_and_shapes(name, expected_params, expected_layers):
    spec = get_spec(name)
    assert spec.num_layers == expected_layers
    assert spec.parameters == expected_params
    shapes = spec.parameter_shapes()
    assert sum(torch.Size(s).numel() for s in shapes.values()) == expected_params


def test_training_models_and_bf16_last_layers():
    assert TRAINING_MODELS == ("qwen3.5-0.8b", "llama3.2-1b", "gemma3-1b")
    for name in TRAINING_MODELS:
        spec = get_spec(name)
        check_bf16_last_layers(spec, "bf16", 0)
        check_bf16_last_layers(spec, "nvfp4", 0)
        check_bf16_last_layers(spec, "nvfp4", 3)
        with pytest.raises(ValueError):
            check_bf16_last_layers(spec, "bf16", 2)
        with pytest.raises(ValueError):
            check_bf16_last_layers(spec, "nvfp4", spec.num_layers)
        with pytest.raises(ValueError):
            check_bf16_last_layers(spec, "nvfp4", -1)


@pytest.mark.parametrize("model_name", TRAINING_MODELS)
def test_hf_config_and_mapping_shapes(model_name):
    spec = get_spec(model_name)
    # Verify map_native_to_hf handles every native parameter name cleanly without dropping or erroring.
    shapes = spec.parameter_shapes()
    native_state = {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}
    hf_state = map_native_to_hf(native_state.items(), spec)
    assert len(hf_state) > 0
    assert torch.equal(hf_state["lm_head.weight"], hf_state["model.embed_tokens.weight"])
    total_unique = sum(t.numel() for k, t in hf_state.items() if not (spec.tie_embeddings and k == "lm_head.weight"))
    assert total_unique == spec.parameters

    # hf_config requires transformers >= 5.12 for Qwen3_5TextConfig; validate when installed.
    try:
        cfg = hf_config(spec)
    except ImportError:
        pytest.skip(f"installed transformers lacks config class for {model_name}")
    assert cfg.hidden_size == spec.hidden_size
    assert cfg.num_hidden_layers == spec.num_layers
    assert cfg.vocab_size == spec.vocab_size
