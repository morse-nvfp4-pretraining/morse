"""Unit tests for ablation selectors, checkpoint sidecars, QUASAR eager reference, and Mosaic E2M1 math."""
from __future__ import annotations

import json
import pytest
import torch

from morse_nvfp4 import ablation_protocol as ap
from morse_nvfp4 import quartet2_backward, quasar


def test_ablation_protocol_valid_and_invalid_selectors():
    assert ap.validate_selection("stock", "morse_4d", "morse_4d", "per_update") == {
        "weight_fit": "stock",
        "backward": "morse_4d",
        "forward": "morse_4d",
        "weight_cache": "per_update",
    }
    assert ap.validate_selection("quasar", "morse_4d", "morse_4d", "per_update")["weight_fit"] == "quasar"
    assert ap.validate_selection("stock", "gradient_eden", "four_six", "per_forward")["backward"] == "gradient_eden"
    assert ap.validate_selection("stock", "morse_4d", "bf16", "per_forward")["forward"] == "bf16"
    assert ap.validate_selection("stock", "morse_4d", "stock", "per_forward")["forward"] == "stock"

    # Invalid combinations must fail cleanly.
    with pytest.raises(ValueError):
        ap.validate_selection("quasar", "morse_4d", "four_six", "per_update")
    with pytest.raises(ValueError):
        ap.validate_selection("stock", "gradient_eden", "morse_4d", "per_forward")
    with pytest.raises(ValueError):
        ap.validate_selection("stock", "morse_4d", "bf16", "per_update")
    with pytest.raises(ValueError):
        ap.validate_selection("stock", "both_eden", "stock", "per_forward")


def test_ablation_contract_and_checkpoint_sidecar(tmp_path):
    cfg = {
        "model": "qwen3.5-0.8b",
        "precision": "nvfp4",
        "linear_quantization": "quartet2",
        "quartet2_forward": "morse_4d",
        "quartet2_backward": "morse_4d",
        "quartet2_weight_cache": "per_update",
    }
    c = ap.contract(cfg)
    assert c["backward"] == "morse_4d"
    assert c["forward"] == "morse_4d"
    assert c["weight_cache"] == "per_update"

    # Non-ablation config returns None.
    assert ap.contract({"model": "qwen3.5-0.8b", "precision": "nvfp4"}) is None

    # Sidecar validation round-trip and tamper detection.
    rank_dir = tmp_path / "rank-0000"
    rank_dir.mkdir()
    sidecar = rank_dir / "ablation-0000100-rank-0000.pt"
    torch.save({"step": 100}, sidecar)
    config_block = {
        "algorithm": ap.ALGORITHM_ID,
        "rank": 0,
        "weight_fit": "stock",
        "backward": "morse_4d",
        "forward": "morse_4d",
        "weight_cache": "per_update",
    }
    snapshot = {"accepted_step": 100, "config": config_block}
    receipt = {
        "schema": 1,
        "rank": 0,
        "step": 100,
        "snapshot": snapshot,
        "config_sha256": ap.json_fingerprint(config_block),
        "bytes": sidecar.stat().st_size,
        "sha256": ap.sha256(sidecar),
    }
    sidecar.with_suffix(".json").write_text(json.dumps(receipt))
    validated = ap.validate_checkpoint(tmp_path, 100, 0, snapshot)
    assert validated["step"] == 100

    # Tampering with bytes must fail.
    sidecar.write_bytes(sidecar.read_bytes() + b"x")
    with pytest.raises(ValueError):
        ap.validate_checkpoint(tmp_path, 100, 0, snapshot)


def test_quasar_row16_search_improves_weighted_error():
    g = torch.Generator().manual_seed(31)
    w = torch.randn(16, 64, generator=g)
    # Strongly anisotropic channel saliency.
    saliency = torch.ones_like(w)
    saliency[:, ::4] = 100.0

    rec_unweighted = quasar.search_row16(w, factors=(1.0,), refine_iterations=0)
    rec_quasar = quasar.search_row16(w, saliency=saliency)

    err_stock = float((saliency * (rec_unweighted.dequantize() - w).square()).sum())
    err_quasar = float((saliency * (rec_quasar.dequantize() - w).square()).sum())
    assert err_quasar <= err_stock + 1e-6

    # All-zero weight rows must remain finite and exact zero.
    z = torch.zeros(4, 32)
    rec_z = quasar.search_row16(z)
    assert torch.equal(rec_z.dequantize(), z)


def test_quartet2_backward_e2m1_ties_to_even():
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    vals = quartet2_backward._values(quartet2_backward._codes_rne(midpoints))
    # Round-to-nearest-even at midpoints: 0.25->0, 0.75->1, 1.25->1, 1.75->2, 2.5->2, 3.5->4, 5.0->4
    expected = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    assert torch.equal(vals, expected)
