"""Unit tests for the morse-bench quantizer benchmark CLI (Tables 1 & 2)."""
from __future__ import annotations

import json
from pathlib import Path

from morse_nvfp4 import bench


def test_benchmark_shapes_are_unit_norm_and_complete():
    shapes = bench.benchmark_shapes(device="cpu", seed=2026)
    expected = {"gaussian", "student_t3", "spike_40sigma", "sparse4", "onehot"}
    assert set(shapes.keys()) == expected
    for name, vec in shapes.items():
        assert vec.shape == (128,)
        assert abs(float(vec.norm()) - 1.0) < 1e-2, f"{name} norm drifted"


def test_morse_4d_matches_table1_and_beats_baselines():
    shapes = bench.benchmark_shapes(device="cpu", seed=2026)
    res_morse = bench.evaluate_encoder(
        bench.BUILTIN_ENCODERS["morse-4d"], shapes, draws=512, chunk=128, gaussian_blocks=2048, gaussian_trials=4,
    )
    res_q2 = bench.evaluate_encoder(
        bench.BUILTIN_ENCODERS["quartet2"], shapes, draws=512, chunk=128, gaussian_blocks=2048, gaussian_trials=4,
    )
    res_sr = bench.evaluate_encoder(
        bench.BUILTIN_ENCODERS["nvidia-sr"], shapes, draws=512, chunk=128, gaussian_blocks=2048, gaussian_trials=4,
    )
    res_usr = bench.evaluate_encoder(
        bench.BUILTIN_ENCODERS["unbiased-sr"], shapes, draws=512, chunk=128, gaussian_blocks=2048, gaussian_trials=4,
    )

    # Table 1 Gaussian one-encode MSE checks: Morse-4d ~6.86, Quartet II ~9.37, NVIDIA SR ~18.84, Unbiased SR ~22.25
    assert 6.75 < res_morse["gaussian_omega_e3"] < 6.95
    assert 9.20 < res_q2["gaussian_omega_e3"] < 9.55
    assert 18.4 < res_sr["gaussian_omega_e3"] < 19.3
    assert 21.8 < res_usr["gaussian_omega_e3"] < 22.7
    assert 2.5 < res_morse["above_unbiased_floor_pct"] < 4.0
    assert res_morse["shapes"]["sparse4"]["bias_pct"] < res_q2["shapes"]["sparse4"]["bias_pct"]


def test_custom_encoder_cli_and_json_export(tmp_path: Path, capsys):
    custom_file = tmp_path / "identity_enc.py"
    custom_file.write_text("def exact_id(x):\n    return x.clone()\n")
    out_json = tmp_path / "scorecard.json"

    rc = bench.main([
        "--encoders", "morse-4d",
        "--encoder", f"{custom_file}:exact_id",
        "--draws", "64",
        "--chunk", "32",
        "--device", "cpu",
        "--markdown",
        "--json", str(out_json),
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Unbiased Floor" in captured
    assert "morse-4d" in captured
    assert "identity_enc:exact_id" in captured
    data = json.loads(out_json.read_text())
    assert data["results"]["identity_enc:exact_id"]["gaussian_omega_e3"] < 1e-9
