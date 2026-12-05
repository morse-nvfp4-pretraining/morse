"""Explicit selector validation and checkpoint sidecar protocol for NVFP4 encoder ablations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .models import TRAINING_MODELS

FIELDS = ("quartet2_weight_fit", "quartet2_backward", "quartet2_forward", "quartet2_weight_cache")
WEIGHT_MODES = ("stock", "quasar")
MORSE_BACKWARD = ("morse_1d", "morse_2d", "morse_4d")
BACKWARD_MODES = ("both_eden", "gradient_eden", *MORSE_BACKWARD)
MORSE_FORWARD_RULES = {"morse_1d": "1d", "morse_2d": "2d", "morse_4d": "4d"}
FORWARD_MODES = ("four_six", *MORSE_FORWARD_RULES, "bf16", "stock")
WEIGHT_CACHES = ("per_forward", "per_update")
ALGORITHM_ID = "morse-ablation-v1"


def json_fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_selection(weight_fit="stock", backward="both_eden", forward="four_six",
                       weight_cache="per_forward"):
    """Validate and normalize a (forward, backward, weight_fit, weight_cache) encoder combination."""
    if (weight_fit not in WEIGHT_MODES or backward not in BACKWARD_MODES
            or forward not in FORWARD_MODES or weight_cache not in WEIGHT_CACHES):
        raise ValueError("unknown NVFP4 ablation selector")
    if weight_fit == "quasar":
        if forward != "morse_4d" or backward not in ("both_eden", *MORSE_BACKWARD):
            raise ValueError("QUASAR weights pair with Morse-4d activations and an MS-EDEN or Morse backward")
    if (forward != "four_six" or weight_cache != "per_forward") and backward not in ("both_eden", *MORSE_BACKWARD):
        raise ValueError("forward encoder and weight-cache choices pair with an MS-EDEN or Morse backward")
    if forward == "bf16" and (weight_fit != "stock" or weight_cache != "per_forward"):
        raise ValueError("BF16 forward has no forward weight encodes to fit or cache")
    if forward == "stock" and (weight_fit != "stock" or weight_cache != "per_forward" or backward not in MORSE_BACKWARD):
        raise ValueError("stock TE forward keeps TE weight caching and pairs with a Morse backward")
    return {"weight_fit": weight_fit, "backward": backward,
            **({"forward": forward} if forward != "four_six" else {}),
            **({"weight_cache": weight_cache} if weight_cache != "per_forward" else {})}


def validate_checkpoint(directory, step, rank, expected_snapshot=None):
    """Verify exact sidecar bytes and JSON receipt using CPU metadata only."""
    directory = Path(directory)
    if (directory / f"rank-{rank:04d}").is_dir():
        directory = directory / f"rank-{rank:04d}"
    path = directory / f"ablation-{step:07d}-rank-{rank:04d}.pt"
    receipt = json.loads(path.with_suffix(".json").read_text())
    snapshot = receipt.get("snapshot", {})
    config = snapshot.get("config", {})
    if (receipt.get("schema") != 1 or receipt.get("rank") != rank
            or receipt.get("step") != step or snapshot.get("accepted_step") != step
            or config.get("algorithm") != ALGORITHM_ID or config.get("rank") != rank
            or receipt.get("config_sha256") != json_fingerprint(config)
            or receipt.get("bytes") != path.stat().st_size
            or receipt.get("sha256") != sha256(path)
            or (expected_snapshot is not None and snapshot != expected_snapshot)):
        raise ValueError("ablation checkpoint receipt differs")
    validate_selection(config.get("weight_fit", "stock"), config.get("backward", "both_eden"),
                       config.get("forward", "four_six"), config.get("weight_cache", "per_forward"))
    return receipt


def contract(config):
    if not any(key in config for key in FIELDS):
        return None
    weight = config.get("quartet2_weight_fit", "stock")
    backward = config.get("quartet2_backward", "both_eden")
    forward = config.get("quartet2_forward", "four_six")
    weight_cache = config.get("quartet2_weight_cache", "per_forward")
    if (config.get("model") not in TRAINING_MODELS
            or config.get("precision") != "nvfp4"
            or config.get("linear_quantization") != "quartet2"
            or config.get("optimizer", "muon") not in ("muon", "adamw")):
        raise ValueError("ablation selectors require a supported model in NVFP4 with linear_quantization='quartet2'")
    selection = validate_selection(weight, backward, forward, weight_cache)
    return {"schema_version": 1, "weight_fit": weight, "backward": backward,
            "moment_rows_per_microbatch": 64, "moment_ema": .95, "groups": "contiguous_1x16",
            **{key: selection[key] for key in ("forward", "weight_cache") if key in selection}}
