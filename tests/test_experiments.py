"""Unit tests for static quantization studies, non-convexity, rotation search, scale_search_lab, and layer_speed."""
from __future__ import annotations

import json
import pytest
import torch

from morse_nvfp4 import quartet2_native
from morse_nvfp4.experiments import (
    common,
    layer_speed,
    morse_ablation_check,
    morse_bridge as mb,
    morse_check,
    nonconvex_group,
    rotation_shared,
    scale_search_lab,
)


def test_morse_bridge_ls_hierarchy_and_best_sets():
    g = torch.Generator().manual_seed(13)
    y = torch.randn(256, mb.GROUP, generator=g)

    def mse(fn):
        q, s = fn(y)
        return float((y - q * s[..., None]).square().mean())

    e_unrounded = mse(mb.ls_exact_unrounded)
    e_e4m3 = mse(mb.ls_exact_e4m3)
    e_neighbor = mse(mb.ls_exact_neighbor)
    e_rounded = mse(mb.ls_exact_rounded)
    e_4d = mse(mb.offsets_rule(mb.OFFSETS_4D))
    e_1d = mse(mb.one)

    assert e_unrounded <= e_e4m3 + 1e-7
    assert e_e4m3 <= e_neighbor + 1e-7
    assert e_neighbor <= e_rounded + 1e-7
    assert e_4d < e_1d

    # Small CPU run of best_sets, gaussian, and rotation_search
    sets = mb.best_sets(torch.Generator().manual_seed(1), groups=128, device="cpu", sizes=(1, 2, 4))
    assert sets["sets"]["4"]["mse_x1e3"] < sets["sets"]["1"]["mse_x1e3"]

    gauss = mb.gaussian(
        {"one": (mb.one, False), "4d": (mb.offsets_rule(mb.OFFSETS_4D), False)},
        torch.Generator().manual_seed(2), groups=512, tensor_groups=512, device="cpu",
    )
    assert gauss["4d"]["mse_x1e3"] < gauss["one"]["mse_x1e3"]

    rot = mb.rotation_search(
        torch.Generator().manual_seed(3), counts=(1, 2), blocks=16, draws=8, device="cpu",
    )
    assert rot["2"]["gaussian"]["mse_x1e3"] < rot["1"]["gaussian"]["mse_x1e3"]


def test_nonconvex_group_reproduces_neighbor_gap():
    analysis = nonconvex_group.analyze_group()
    opt_err = analysis["continuous_optimum"]["error"]
    best_err = analysis["best_e4m3"]["error"]
    neighbor_err = min(analysis["neighbor_below"]["error"], analysis["neighbor_above"]["error"])
    assert opt_err <= best_err
    # On group 15801, the global best E4M3 microscale strictly beats both E4M3 neighbors of the continuous optimum.
    assert best_err < neighbor_err
    assert analysis["better_neighbor_over_best_e4m3"] > 1.2


def test_rotation_shared_small_cpu_run():
    res = rotation_shared.run(
        counts=(1, 2), row_counts=(1, 4), elements=1024, battery_draws=8, battery_chunk=8, seed=7, device="cpu"
    )
    assert "K1_rows1" in res["mse_x1e3"]
    assert "K2_rows4" in res["mse_x1e3"]
    assert "battery_K2_rows1" in res


def test_patched_eval_hooks_always_restores():
    orig_rot = morse_check._rotations
    orig_dec = quartet2_native.decode
    with pytest.raises(RuntimeError, match="boom"):
        with morse_ablation_check.patched_eval_hooks():
            assert morse_check._rotations is not orig_rot
            assert quartet2_native.decode is not orig_dec
            raise RuntimeError("boom")
    assert morse_check._rotations is orig_rot
    assert quartet2_native.decode is orig_dec


def test_morse_bridge_cli_validates_missing_dependencies(tmp_path):
    with pytest.raises(ValueError, match="sets"):
        mb.main(["--output", str(tmp_path / "run1"), "--parts", "gaussian"])
    sets_file = tmp_path / "sets.json"
    sets_file.write_text(json.dumps({"sets": {"sets": {"4": {"offsets": list(mb.OFFSETS_4D)}}}}))
    with pytest.raises(ValueError, match="gaussian"):
        mb.main(["--output", str(tmp_path / "run2"), "--parts", "battery", "--sets", str(sets_file)])


def test_scale_search_lab_parsers_and_source_present():
    assert scale_search_lab.SOURCE.is_file()
    assert scale_search_lab.kernel("_Z6lanes4ILi4EEvPf") == ("lanes4", 4)
    assert scale_search_lab.kernel("_Z8ls_exactPf") == ("ls_exact", None)

    ptxas = (
        "ptxas info    : Compiling entry function '_Z6lanes4ILi4EEvPf' for 'sm_100a'\n"
        "ptxas info    : Function properties for _Z6lanes4ILi4EEvPf\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 42 registers, 0 bytes smem\n"
    )
    res = scale_search_lab.resources(ptxas)
    assert res["_Z6lanes4ILi4EEvPf"]["registers"] == 42
    assert res["_Z6lanes4ILi4EEvPf"]["spill_stores"] == 0

    listing = (
        "Function : _Z6lanes4ILi4EEvPf\n"
        "/*0010*/   @P0 FFMA.FTZ R1, R2, R3, R4 ;\n"
        "/*0020*/       SHFL.BFLY PT, R5, R1, 0x1, 0x1f ;\n"
    )
    hist = scale_search_lab.sass(listing)
    assert hist["_Z6lanes4ILi4EEvPf"] == {"FFMA": 1, "SHFL": 1}


def test_layer_speed_and_common_helpers(tmp_path):
    assert layer_speed.module_name("linear_qkv") == "decoder.layers.0.self_attention.linear_qkv"
    assert layer_speed.module_name("linear_fc2") == "decoder.layers.0.mlp.linear_fc2"
    assert layer_speed.is_gemm("nvjet_tst_128x128_gemm_kernel")
    assert not layer_speed.is_gemm("morse_gemm_quantize_kernel")
    assert set(layer_speed.DENSE) == {"llama3.2-1b", "llama3.1-8b", "llama3.1-70b", "llama3.1-405b"}

    assert common.update_elements("qwen3.5-0.8b") > 0

    # Manifest validation + path traversal protection
    cap = tmp_path / "m0.pt"
    cap.write_bytes(b"payload")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "rank": 0,
        "complete": True,
        "expected_modules": ["m0"],
        "captures": [{"module": "m0", "file": "m0.pt", "bytes": 7, "sha256": common.file_sha256(cap)}],
    }))
    path, loaded = common.load_manifest(manifest)
    assert path == manifest.resolve()
    assert loaded["complete"] is True

    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text(json.dumps({
        "schema_version": 1,
        "rank": 0,
        "complete": True,
        "expected_modules": ["m0"],
        "captures": [{"module": "m0", "file": "../escape.pt", "bytes": 7, "sha256": "0" * 64}],
    }))
    with pytest.raises(ValueError):
        common.load_manifest(bad_manifest)
