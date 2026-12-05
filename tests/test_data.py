"""Unit tests for DCLM stratified sampling, streaming TokenWindowLoader, and held-out panel loading."""
from __future__ import annotations

import hashlib
import json
import numpy as np
import pytest

from morse_nvfp4 import heldout, prepare_data
from morse_nvfp4.token_loader import TokenWindowLoader


def test_stratified_midpoint_and_broad_file_assignment():
    idx = prepare_data.stratified_midpoint_indices(100, 10)
    assert idx == [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]
    assert len(set(idx)) == 10

    files = [f"shard-{i:04d}.parquet" for i in range(100)]
    assigned = prepare_data.assign_broad_file_sample(files, train_count=16, validation_count=4)
    assert len(assigned["train"]) == 16
    assert len(assigned["validation"]) == 4
    assert set(assigned["train"]).isdisjoint(assigned["validation"])
    # Deterministic across repeated calls
    assert assigned == prepare_data.assign_broad_file_sample(files, train_count=16, validation_count=4)


def test_token_window_loader_determinism_and_cursor_resume(tmp_path):
    seq_len = 16
    mbs = 2
    gbs = 8
    dp = 2
    steps = 5
    total_tokens = steps * gbs * (seq_len + 1) + 17
    arr = np.arange(total_tokens, dtype=np.int32) % 1000
    bin_path = tmp_path / "train.bin"
    bin_path.write_bytes(arr.tobytes())

    loader0 = TokenWindowLoader(
        bin_path, sequence_length=seq_len, micro_batch_size=mbs, global_batch_size=gbs,
        vocab_size=1024, data_parallel_size=dp, data_parallel_rank=0,
    )
    loader1 = TokenWindowLoader(
        bin_path, sequence_length=seq_len, micro_batch_size=mbs, global_batch_size=gbs,
        vocab_size=1024, data_parallel_size=dp, data_parallel_rank=1,
    )
    try:
        assert loader0.available_steps == steps
        b0 = loader0.next_batch()
        b1 = loader1.next_batch()
        assert b0.tokens.shape == (mbs, seq_len)
        assert b0.labels.shape == (mbs, seq_len)
        # Disjoint across DP ranks
        assert not np.array_equal(b0.tokens, b1.tokens)
        # Labels are shifted by 1 token relative to inputs
        np.testing.assert_array_equal(b0.tokens[:, 1:], b0.labels[:, :-1])

        # Exact cursor resume matches uninterrupted reading
        state = loader0.state_dict()
        expected_next = loader0.next_batch()
        resumed = TokenWindowLoader(
            bin_path, sequence_length=seq_len, micro_batch_size=mbs, global_batch_size=gbs,
            vocab_size=1024, data_parallel_size=dp, data_parallel_rank=0,
        )
        try:
            resumed.load_state_dict(state)
            actual_next = resumed.next_batch()
            np.testing.assert_array_equal(actual_next.tokens, expected_next.tokens)
            np.testing.assert_array_equal(actual_next.labels, expected_next.labels)
        finally:
            resumed.close()
    finally:
        loader0.close()
        loader1.close()


def test_heldout_panel_load_and_sha_verification(tmp_path):
    seq_len = 8
    windows = 4
    tokens = np.arange(windows * (seq_len + 1), dtype=np.int32) % 500
    panel_file = tmp_path / "panels.bin"
    panel_file.write_bytes(tokens.tobytes())
    panel_sha = hashlib.sha256(panel_file.read_bytes()).hexdigest()

    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "schema": heldout.SCHEMA,
        "model": "qwen3.5-0.8b",
        "sequence_length": seq_len,
        "file": panel_file.name,
        "bytes": panel_file.stat().st_size,
        "sha256": panel_sha,
        "windows": windows,
        "window_shards": [f"shard-{i}.parquet" for i in range(windows)],
        "panels": {
            "validation_continuation": {"start_window": 0, "sequences": windows},
        },
    }
    manifest_path.write_text(json.dumps(manifest))
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    loaded = heldout.load(manifest_path, "qwen3.5-0.8b", expected_sha256=manifest_sha, verify_data=True)
    assert loaded["manifest_sha256"] == manifest_sha
    assert loaded["panels"]["validation_continuation"]["sequences"] == windows

    with pytest.raises(ValueError):
        heldout.load(manifest_path, "llama3.2-1b")
    with pytest.raises(ValueError):
        heldout.load(manifest_path, "qwen3.5-0.8b", expected_sha256="0" * 64)
