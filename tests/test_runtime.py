"""Unit tests validating every release config, training budgets, branching, and the train CLI."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from morse_nvfp4 import runtime, train

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"


def _all_configs():
    return sorted(CONFIG_ROOT.rglob("*.json"))


def test_all_release_configs_validate_and_match_budgets():
    paths = _all_configs()
    assert len(paths) == 63

    expected_updates = {
        ("qwen3.5-0.8b", 20): 7176,
        ("qwen3.5-0.8b", 25): 8970,
        ("qwen3.5-0.8b", 50): 17939,
        ("qwen3.5-0.8b", 100): 35877,
        ("llama3.2-1b", 20): 11786,
        ("gemma3-1b", 20): 9536,
    }
    for path in paths:
        cfg = json.loads(path.read_text())
        runtime.validate_config(cfg)
        budget = runtime.training_budget(cfg)
        key = (cfg["model"], cfg["tokens_per_parameter"])
        assert budget["train_updates"] == expected_updates[key], f"unexpected budget for {path}"
        if "warmup" in path.parts:
            assert budget["stop_updates"] == 100
        else:
            assert budget["stop_updates"] == budget["train_updates"]


def test_wsd_decay_updates_and_branch_validation(tmp_path):
    cfg = json.loads((CONFIG_ROOT / "qwen3_5_0.8b/long_horizon/50tpp_morse_4d.json").read_text())
    budget = runtime.training_budget(cfg)
    assert budget["train_updates"] == 17939
    decay = runtime.wsd_decay_updates(cfg, budget["train_updates"])
    assert decay == 3588
    assert 14300 <= budget["train_updates"] - decay

    # Valid decay branch at step 14300
    valid = {**cfg, "decay_branch": {"stage": str(tmp_path.resolve()), "step": 14300}}
    runtime.validate_config(valid)

    # Invalid: step after decay start
    too_late = {**cfg, "decay_branch": {"stage": str(tmp_path.resolve()), "step": 15000}}
    with pytest.raises(ValueError):
        runtime.validate_config(too_late)

    # Invalid: relative path
    rel = {**cfg, "decay_branch": {"stage": "relative/path", "step": 14300}}
    with pytest.raises(ValueError):
        runtime.validate_config(rel)


def test_saved_checkpoint_step_validation(tmp_path):
    cfg = {
        "model": "llama3.2-1b",
        "precision": "bf16",
        "sequence_length": 8192,
        "micro_batch_size": 4,
        "global_batch_size": 16,
        "data_parallel_size": 2,
        "warmup_updates": 2,
        "measured_updates": 2,
        "seed": 2027,
        "throughput_loss": "stock",
        "throughput_conv": "stock",
        "throughput_gdn_split": "stock",
    }
    ckpt = tmp_path / "checkpoints"
    (ckpt / "iter_0000100").mkdir(parents=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text("100\n")
    for rank in range(2):
        rdir = tmp_path / f"rank-{rank:04d}"
        rdir.mkdir()
        (rdir / "checkpoint-0100.json").write_text(json.dumps({
            "step": 100,
            "consumed_train_samples": 100 * 16,
        }))
    assert runtime.saved_checkpoint_step(tmp_path, cfg) == 100

    # Corrupt sample count on rank 1 -> must fail
    (tmp_path / "rank-0001/checkpoint-0100.json").write_text(json.dumps({
        "step": 100,
        "consumed_train_samples": 99 * 16,
    }))
    with pytest.raises(ValueError):
        runtime.saved_checkpoint_step(tmp_path, cfg)


def test_train_cli_resolve_and_dry_run(tmp_path, capsys):
    cfg_path = CONFIG_ROOT / "qwen3_5_0.8b/muon/morse_4d.json"
    run_dir = tmp_path / "run-morse"
    manifest = tmp_path / "dataset-manifest.json"
    manifest.write_text('{"schema_version": 1}\n')

    train.main([
        "--config", str(cfg_path),
        "--run-dir", str(run_dir),
        "--dataset-manifest", str(manifest),
        "--gpus", "4",
        "--max-updates", "200",
        "--dry-run",
    ])
    out = json.loads(capsys.readouterr().out)
    assert out["config"]["max_updates"] == 200
    assert out["config"]["data_parallel_size"] == 4
    assert len(out["config"]["dataset_manifest_sha256"]) == 64
    assert "--nproc-per-node=4" in out["command"]
    assert "morse_nvfp4.runtime" in out["command"]
