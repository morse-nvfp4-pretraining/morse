"""Real-token data validation, RealForward training step wrapper, and common BF16 evaluation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from .evidence import data_parallel_rank, data_parallel_size, gather
from .models import data_spec, get_spec
from .token_loader import TokenWindowLoader


def _sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _is_sha256(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def validate_manifest(path, model, *, verify_hashes=False, expected_sha256=None):
    """Validate pinned model/tokenizer identity and prepared split capacity."""
    path = Path(path).resolve()
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("dataset manifest must be a small provenance record")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and (not _is_sha256(expected_sha256) or digest != expected_sha256):
        raise ValueError("dataset manifest SHA256 differs from expected value")
    record = json.loads(raw)
    spec = data_spec(model)
    if (not isinstance(record, dict) or type(record.get("schema_version")) is not int
            or record["schema_version"] != 1
            or record.get("model") != spec.name
            or record.get("token_format") != "int32-le"
            or record.get("append_eos") is not True
            or record.get("train_validation_source_files_disjoint") is not True):
        raise ValueError("dataset manifest does not satisfy the int32-le real-token contract")
    tokenizer = record.get("tokenizer", {})
    expected = {"name": spec.hf_model_id, "revision": spec.hf_revision,
                "eos_token_id": spec.eos_token_id, "vocab_size": spec.vocab_size}
    if (not isinstance(tokenizer, dict)
            or any(tokenizer.get(key) != value for key, value in expected.items())
            or not _is_sha256(tokenizer.get("sha256"))):
        raise ValueError("dataset tokenizer differs from the pinned model tokenizer")
    splits = record.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "validation"}:
        raise ValueError("dataset requires train and validation token splits")
    normalized = {}
    for name, split in splits.items():
        if not isinstance(split, dict):
            raise ValueError("invalid dataset split record")
        relative = split.get("file")
        if (not isinstance(relative, str) or not relative
                or Path(relative).is_absolute() or ".." in Path(relative).parts):
            raise ValueError("token file must be relative to its dataset manifest")
        token_file = (path.parent / relative).resolve()
        if not token_file.is_relative_to(path.parent):
            raise ValueError("token file escapes its dataset directory")
        tokens, size = split.get("tokens"), split.get("bytes")
        if (type(tokens) is not int or tokens <= 0 or type(size) is not int
                or size != tokens * 4 or not _is_sha256(split.get("sha256"))):
            raise ValueError("token split requires an int32 size and SHA256 receipt")
        if not token_file.is_file() or token_file.stat().st_size != size:
            raise ValueError("actual token file size differs from its manifest")
        if verify_hashes and _sha256(token_file) != split["sha256"]:
            raise ValueError("actual token file SHA256 differs from its manifest")
        normalized[name] = {**split, "path": str(token_file)}
    if normalized["train"]["path"] == normalized["validation"]["path"]:
        raise ValueError("train and validation must use separate token files")
    return {**record, "manifest_path": str(path), "manifest_sha256": digest,
            "splits": normalized, "full_hashes_verified": bool(verify_hashes)}


class RealForward:
    """Replace Megatron's mock token batch with deterministic windows from TokenWindowLoader."""

    def __init__(self, manifest, config, rank, *, train_steps):
        self.config, self.train_steps = config, train_steps
        if manifest.get("model") != data_spec(config["model"]).name:
            raise ValueError("dataset and training model identities differ")
        if type(train_steps) is not int or train_steps <= 0:
            raise ValueError("train_steps must be a positive integer")
        self.batch_hashes, self.sequence_ids = [], []
        self.read_seconds = 0.
        self.microbatch_started = []
        self.before_microbatch = None
        self.loader = TokenWindowLoader(manifest["splits"]["train"]["path"],
            sequence_length=config["sequence_length"], micro_batch_size=config["micro_batch_size"],
            global_batch_size=config["global_batch_size"], data_parallel_size=data_parallel_size(config),
            data_parallel_rank=data_parallel_rank(rank, config), vocab_size=get_spec(config["model"]).vocab_size)
        try:
            self.loader.require_steps(train_steps)
        except BaseException:
            self.loader.close()
            raise

    def set_consumed_samples(self, consumed_samples):
        batch = self.config["global_batch_size"]
        if (type(consumed_samples) is not int or consumed_samples < 0
                or consumed_samples % batch or consumed_samples > self.train_steps * batch):
            raise ValueError("consumed samples must describe completed updates within the training budget")
        state = self.loader.state_dict()
        state["consumed_microbatches"] = consumed_samples // (data_parallel_size(self.config) * self.config["micro_batch_size"])
        self.loader.load_state_dict(state)

    def __call__(self, state, data_iterator, model, return_schedule_plan=False):
        from megatron.bridge.training.gpt_step import forward_step

        raw = next(data_iterator)
        if self.before_microbatch is not None:
            self.before_microbatch(len(self.microbatch_started))
        started = time.perf_counter()
        self.microbatch_started.append(started)
        batch = self.loader.next_batch()
        self.read_seconds += time.perf_counter() - started
        if tuple(raw["tokens"].shape) != tuple(batch.tokens.shape):
            raise RuntimeError("native batch template shape differs from real token windows")
        raw = {**raw, "tokens": batch.tokens, "labels": batch.labels}
        self.batch_hashes.append(batch.content_sha256)
        self.sequence_ids.extend(batch.sequence_ids)
        return forward_step(state, iter([raw]), model, return_schedule_plan)

    def close(self):
        self.loader.close()


def evaluate(context, manifest, config, rank, *, sequences=32, panel=None):
    """Evaluate held-out token windows in a common BF16 forward pass."""
    import torch
    from .precision import bf16_graph

    if manifest.get("model") != data_spec(config["model"]).name:
        raise ValueError("dataset and evaluation model identities differ")
    path, start = manifest["splits"]["validation"]["path"], 0
    if panel is not None:
        source, name = panel
        if source["model"] != data_spec(config["model"]).name or source["sequence_length"] != config["sequence_length"]:
            raise ValueError("held-out panel and evaluation contract differ")
        path, start, sequences = source["path"], source["panels"][name]["start_window"], source["panels"][name]["sequences"]
    native = context.model[0]
    while hasattr(native, "module"):
        native = native.module
    device = next(native.parameters()).device
    rows = []
    started = time.perf_counter()
    with TokenWindowLoader(path,
            sequence_length=config["sequence_length"], micro_batch_size=1,
            global_batch_size=sequences, data_parallel_size=data_parallel_size(config),
            data_parallel_rank=data_parallel_rank(rank, config),
            vocab_size=get_spec(config["model"]).vocab_size,
            start_token=start * (config["sequence_length"] + 1)) as loader:
        loader.require_steps(1)
        with torch.no_grad(), bf16_graph(native):
            for microbatch in range(loader.accumulation_steps):
                batch = loader.batch(0, microbatch)
                tokens, labels = batch.tokens.to(device), batch.labels.to(device)
                positions = torch.arange(tokens.shape[1], device=device).unsqueeze(0)
                losses = native(input_ids=tokens, position_ids=positions, attention_mask=None, labels=labels)
                if not torch.is_tensor(losses) or losses.numel() != tokens.numel():
                    raise RuntimeError("common evaluation must return one loss per token")
                ce = float(losses.double().mean())
                if not math.isfinite(ce):
                    raise RuntimeError("nonfinite common BF16 validation loss")
                rows.append({"sequence_id": batch.sequence_ids[0], "ce": ce, "content_sha256": batch.content_sha256})
    rows = sorted([row for record in gather(rows) for row in record], key=lambda row: row["sequence_id"])
    if len(rows) != sequences or {row["sequence_id"] for row in rows} != set(range(sequences)):
        raise RuntimeError("validation panel contains missing or repeated sequences")
    ce = statistics.mean(row["ce"] for row in rows)
    return {"mean_ce": ce, "perplexity": math.exp(ce) if ce < 709 else None,
            "windows": rows, "seconds": max(gather(time.perf_counter() - started)),
            "precision": "bf16", "tokens": sequences * config["sequence_length"],
            **({"panel": panel[1], "start_window": start, "panel_manifest_sha256": panel[0]["manifest_sha256"]}
               if panel is not None else {})}
