"""Held-out evaluation panels (256-sequence in-run panel and 1,024-sequence final panel) from DCLM validation shards."""
from __future__ import annotations

import argparse
from array import array
import hashlib
import json
from pathlib import Path
import sys
import uuid

from .evidence import atomic_json
from .models import data_spec, get_spec
from .prepare_data import sha256, split_inputs

SCHEMA = "heldout-panels-v1"
ROUND, ROUNDS = 32, 5
PANELS = {"inrun": (0, 1), "final": (1, ROUNDS)}


def _tokenizer_fingerprint(directory):
    files = [{"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
             for path in sorted(Path(directory).iterdir()) if path.is_file()]
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _shard_windows(path, skip_rows, windows, stride, tokenizer, spec, batch_size=64):
    need, tokens = windows * stride, array("i")
    digest, rows, size, documents, truncated = hashlib.sha256(), 0, 0, 0, False
    with Path(path).open("rb") as stream:
        for _ in range(skip_rows):
            if not stream.readline():
                raise ValueError("validation shard is shorter than its skipped prefix")
        batch = []
        while len(tokens) < need:
            line = stream.readline()
            if line:
                row = json.loads(line)
                if not isinstance(row.get("text"), str):
                    raise ValueError("raw JSONL rows require a string text field")
                digest.update(line)
                rows, size = rows + 1, size + len(line)
                batch.append(row["text"])
            if batch and (len(batch) == batch_size or not line):
                for ids in tokenizer(batch, add_special_tokens=False, return_attention_mask=False,
                                     return_token_type_ids=False)["input_ids"]:
                    ids = list(ids) + [spec.eos_token_id]
                    if any(type(value) is not int or not 0 <= value < spec.vocab_size for value in ids):
                        raise ValueError("tokenizer emitted an out-of-vocabulary token")
                    if len(tokens) < need:
                        documents += 1
                        truncated = len(tokens) + len(ids) > need
                    tokens.extend(ids)
                batch = []
            if not line and len(tokens) < need:
                raise ValueError("validation shard exhausted before its panel windows")
    record = {"skipped_rows": skip_rows, "rows": rows, "bytes": size, "sha256": digest.hexdigest(),
              "documents": documents, "tokens_used": need, "final_document_truncated": truncated}
    return tokens[:need], record


def build(dataset_root, raw_root, output, *, model="qwen3.5-0.8b", sequence_length=8192, tokenizer=None):
    dataset_root, raw_root, output = Path(dataset_root).resolve(), Path(raw_root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    spec = get_spec(model)
    dataset = json.loads((dataset_root / "manifest.json").read_text())
    raw_manifest = json.loads((raw_root / "manifest.json").read_text())
    if (dataset.get("model") != model or dataset["source"]["raw_manifest_sha256"] != sha256(raw_root / "manifest.json")
            or _tokenizer_fingerprint(dataset_root / "tokenizer") != dataset["tokenizer"]["sha256"]):
        raise ValueError("dataset, raw corpus or tokenizer identity differs")
    paths, records = split_inputs(raw_root, raw_manifest, "validation")
    val_prefix = dataset["splits"]["validation"]["source_prefix_read"]
    if val_prefix["bytes"] > records[0]["jsonl_bytes"]:
        raise ValueError("the initial validation prefix must lie inside the first shard")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(dataset_root / "tokenizer", local_files_only=True, trust_remote_code=False)
    stride, per_shard = sequence_length + 1, ROUND * ROUNDS
    streams, shards = [], []
    for index, (path, record) in enumerate(zip(paths, records, strict=True)):
        skip = val_prefix["rows"] if index == 0 else 0
        tokens, receipt = _shard_windows(path, skip, per_shard, stride, tokenizer, spec)
        if sys.byteorder != "little":
            tokens.byteswap()
        streams.append(tokens.tobytes())
        shards.append({"jsonl_path": record["jsonl_path"], "jsonl_sha256": record["jsonl_sha256"], **receipt})
        print(json.dumps({"event": "shard_ready", "shard": index, **receipt}), flush=True)
    partial = output.with_name("." + output.name + ".partial-" + uuid.uuid4().hex)
    partial.mkdir(parents=True)
    digest, window_shards, window_sha256 = hashlib.sha256(), [], []
    width = 4 * stride
    with (partial / "panels.bin").open("xb") as stream:
        for r in range(ROUNDS):
            for s, data in enumerate(streams):
                for w in range(r * ROUND, (r + 1) * ROUND):
                    block = data[w * width:(w + 1) * width]
                    stream.write(block)
                    digest.update(block)
                    window_shards.append(s)
                    window_sha256.append(hashlib.sha256(block).hexdigest())
    windows = len(window_shards)
    per_round = ROUND * len(streams)
    manifest = {"schema": SCHEMA, "model": model, "sequence_length": sequence_length, "token_format": "int32-le",
                "append_eos": spec.eos_token_id, "tokenizer_sha256": dataset["tokenizer"]["sha256"],
                "dataset_manifest_sha256": sha256(dataset_root / "manifest.json"),
                "raw_manifest_sha256": dataset["source"]["raw_manifest_sha256"],
                "file": "panels.bin", "windows": windows, "tokens": windows * stride, "bytes": windows * width,
                "sha256": digest.hexdigest(),
                "layout": f"rounds of {ROUND} consecutive windows per shard, shards in source order",
                "panels": {name: {"start_window": a * per_round, "sequences": (b - a) * per_round}
                           for name, (a, b) in PANELS.items()},
                "shards": shards, "window_shards": window_shards, "window_sha256": window_sha256}
    atomic_json(partial / "manifest.json", manifest)
    partial.rename(output)
    return {"output": str(output), "manifest_sha256": sha256(output / "manifest.json"),
            "windows": windows, "sha256": manifest["sha256"]}


def load(path, model, expected_sha256=None, *, verify_data=False):
    path = Path(path).resolve()
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("held-out manifest must be a small provenance record")
    digest = sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("held-out manifest SHA256 differs")
    manifest = json.loads(path.read_text())
    data = (path.parent / manifest.get("file", "")).resolve()
    stride = manifest.get("sequence_length", 0) + 1
    if (manifest.get("schema") != SCHEMA or manifest.get("model") != data_spec(model).name or not data.is_relative_to(path.parent)
            or not data.is_file() or data.stat().st_size != manifest["bytes"]
            or manifest["bytes"] != 4 * manifest["windows"] * stride
            or len(manifest["window_shards"]) != manifest["windows"]
            or any(spec["start_window"] < 0 or spec["sequences"] <= 0
                   or spec["start_window"] + spec["sequences"] > manifest["windows"]
                   for spec in manifest["panels"].values())):
        raise ValueError("held-out manifest or token file differs")
    if verify_data and sha256(data) != manifest["sha256"]:
        raise ValueError("held-out token file SHA256 differs")
    return {**manifest, "manifest_path": str(path), "manifest_sha256": digest, "path": str(data)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="prepared dataset with pinned tokenizer")
    parser.add_argument("--raw-root", type=Path, required=True, help="raw DCLM corpus behind that dataset")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--model", default="qwen3.5-0.8b")
    args = parser.parse_args(argv)
    print(json.dumps({"event": "heldout_ready", **build(args.dataset_root, args.raw_root, args.output,
                                                       model=args.model)}), flush=True)


if __name__ == "__main__":
    main()
