"""Download DCLM-Baseline shards and tokenize disjoint train/validation splits into int32-le streams.

Subcommands:
  fetch-dclm: download a deterministic file-disjoint sample of ``mlfoundations/dclm-baseline-1.0-parquet``
              (pinned revision ``817d6752765f6a41261085171dd546b104f60626``) into JSONL shards and write
              ``manifest.json``.
  tokenize:   tokenize a prepared raw directory (or custom JSONL files) with a model's pinned tokenizer
              and EOS token into ``train.bin``, ``validation.bin``, and ``manifest.json``.
"""
from __future__ import annotations

import argparse
from array import array
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import uuid

from .evidence import atomic_json
from .models import get_spec

DATASET = "mlfoundations/dclm-baseline-1.0-parquet"
DATASET_REVISION = "817d6752765f6a41261085171dd546b104f60626"
SAMPLING_ALGORITHM = "lexical-manifest-stratified-midpoint-v1"
SPLITS = ("train", "validation")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


# ------------------------------------------------------------------------------------------------- DCLM raw shard fetch
def stratified_midpoint_indices(population: int, count: int) -> list[int]:
    """Select one deterministic midpoint from each of ``count`` equal strata."""
    if population < 0 or count < 0:
        raise ValueError("population and count must be non-negative")
    if count > population:
        raise ValueError(f"cannot select {count} items from a population of {population}")
    if count == 0:
        return []
    return [((2 * ordinal + 1) * population) // (2 * count) for ordinal in range(count)]


def assign_broad_file_sample(files: list, *, train_count: int, validation_count: int) -> dict[str, list]:
    """Deterministically select file-disjoint train and validation shards across the sorted repository manifest."""
    ordered = sorted(files, key=lambda item: str(getattr(item, "rfilename", item)))
    total = train_count + validation_count
    selected = [ordered[index] for index in stratified_midpoint_indices(len(ordered), total)]
    validation_positions = set(stratified_midpoint_indices(total, validation_count))
    result = {
        "train": [item for index, item in enumerate(selected) if index not in validation_positions],
        "validation": [item for index, item in enumerate(selected) if index in validation_positions],
    }
    if len(result["train"]) != train_count or len(result["validation"]) != validation_count:
        raise RuntimeError("source sampling count mismatch")
    return result


def fetch_dclm(output_root: Path, *, train_files: int = 512, validation_files: int = 8,
               cache_dir: Path | None = None):
    """Download pinned DCLM parquet shards from Hugging Face and materialize per-source JSONL shards."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.dataset_info(repo_id=DATASET, revision=DATASET_REVISION, files_metadata=True)
    if info.sha != DATASET_REVISION:
        raise RuntimeError(f"dataset resolved to {info.sha}, expected {DATASET_REVISION}")
    candidates = [s for s in info.siblings if s.rfilename.startswith("filtered/") and s.rfilename.endswith(".parquet")]
    selected = assign_broad_file_sample(candidates, train_count=train_files, validation_count=validation_files)
    splits = {}
    for split in SPLITS:
        shard_dir = output_root / "shards" / split
        shard_dir.mkdir(parents=True, exist_ok=True)
        source_files, jsonl_shards, total_bytes = [], [], 0
        for index, sibling in enumerate(selected[split]):
            local_parquet = Path(hf_hub_download(repo_id=DATASET, repo_type="dataset", filename=sibling.rfilename,
                                                 revision=DATASET_REVISION, cache_dir=cache_dir))
            rel = Path("shards") / split / f"{index:06d}.jsonl"
            dest = output_root / rel
            if not dest.exists():
                tmp = dest.with_suffix(".jsonl.tmp")
                with tmp.open("wb") as out:
                    pf = pq.ParquetFile(local_parquet)
                    for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
                        for text in batch.column(0).to_pylist():
                            if isinstance(text, str):
                                out.write((json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8"))
                os.replace(tmp, dest)
            size, digest = dest.stat().st_size, sha256(dest)
            total_bytes += size
            lfs = getattr(sibling, "lfs", None)
            source_files.append({"path": sibling.rfilename, "bytes": getattr(sibling, "size", None),
                                 "blob_id": getattr(sibling, "blob_id", None),
                                 "lfs_sha256": getattr(lfs, "sha256", None) if lfs is not None else None})
            jsonl_shards.append({"jsonl_path": str(rel), "jsonl_bytes": size, "jsonl_sha256": digest})
            print(json.dumps({"event": "raw_shard_ready", "split": split, "index": index,
                              "total": len(selected[split]), "bytes": size}), flush=True)
        splits[split] = {"selected_file_count": len(source_files), "source_files": source_files,
                         "jsonl_shards": jsonl_shards, "jsonl_bytes": total_bytes}
    manifest = {"schema": 2, "dataset_id": DATASET, "dataset_revision": DATASET_REVISION,
                "selection_algorithm": SAMPLING_ALGORITHM, "raw_layout": "per-source-jsonl-v1",
                "splits": splits}
    atomic_json(output_root / "manifest.json", manifest)
    print(json.dumps({"event": "dclm_raw_ready", "manifest": str(output_root / "manifest.json"),
                      "manifest_sha256": sha256(output_root / "manifest.json")}), flush=True)
    return manifest


# ------------------------------------------------------------------------------------------------- Tokenization
def split_inputs(raw_root, source, split):
    raw_root = Path(raw_root).resolve()
    record = source["splits"][split]
    if source.get("raw_layout", "monolithic-jsonl-v1") == "monolithic-jsonl-v1":
        records = [{"jsonl_path": split + ".jsonl", "jsonl_bytes": record["jsonl_bytes"],
                    "jsonl_sha256": record["jsonl_sha256"]}]
    else:
        records = record["jsonl_shards"]
        if len(records) != record["selected_file_count"]:
            raise ValueError("raw shard count differs from the source inventory")
    paths = []
    for row in records:
        relative = Path(row["jsonl_path"])
        path = (raw_root / relative).resolve()
        if (relative.is_absolute() or ".." in relative.parts
                or not path.is_relative_to(raw_root) or path in paths
                or type(row["jsonl_bytes"]) is not int or row["jsonl_bytes"] <= 0
                or not _is_sha256(row["jsonl_sha256"])
                or not path.is_file() or path.stat().st_size != row["jsonl_bytes"]):
            raise ValueError("raw source path, size or digest record differs")
        paths.append(path)
    if not paths or sum(row["jsonl_bytes"] for row in records) != record["jsonl_bytes"]:
        raise ValueError("raw shard byte total differs")
    return paths, records


def raw_sources(raw_root, *, verify_hashes=False):
    raw_root = Path(raw_root)
    manifest_path = raw_root / "manifest.json"
    source = json.loads(manifest_path.read_text())
    if (source.get("schema") != 2 or source.get("dataset_id") != DATASET
            or source.get("dataset_revision") != DATASET_REVISION
            or source.get("selection_algorithm") != SAMPLING_ALGORITHM
            or source.get("raw_layout", "monolithic-jsonl-v1") not in
                ("monolithic-jsonl-v1", "per-source-jsonl-v1")):
        raise ValueError("expected a pinned DCLM raw manifest (run `fetch-dclm` first)")
    sets, result = {}, {}
    for split in SPLITS:
        record = source["splits"][split]
        files = record["source_files"]
        paths = [row["path"] for row in files]
        if not paths or len(set(paths)) != len(paths) or len(paths) != record["selected_file_count"]:
            raise ValueError("raw source inventory is empty or duplicated")
        sets[split] = set(paths)
        inputs, records = split_inputs(raw_root, source, split)
        result[split] = {"bytes": record["jsonl_bytes"], "source_files": len(paths),
                         "jsonl_files": len(inputs), "sha256_verified": verify_hashes}
        if len(inputs) == 1:
            result[split].update(file=records[0]["jsonl_path"], sha256=records[0]["jsonl_sha256"])
        if verify_hashes:
            for path, row in zip(inputs, records, strict=True):
                print(json.dumps({"event": "verify_raw_sha256", "split": split, "file": path.name}), flush=True)
                if sha256(path) != row["jsonl_sha256"]:
                    raise ValueError("raw source SHA-256 differs: " + split)
    if sets["train"] & sets["validation"]:
        raise ValueError("raw train and validation source files overlap")
    if set(split_inputs(raw_root, source, "train")[0]) & set(split_inputs(raw_root, source, "validation")[0]):
        raise ValueError("raw train and validation must be separate files")
    return {"dataset": DATASET, "revision": DATASET_REVISION,
            "raw_manifest_sha256": sha256(manifest_path), "files": result,
            "verification": ("complete input sizes and SHA256" if verify_hashes else
                             "input sizes and manifest provenance; consumed prefixes hashed per split")}


def document_batches(path, batch_size):
    batch = []
    digest = hashlib.sha256()
    size = rows = 0
    paths = [path] if isinstance(path, (str, Path)) else path
    for source in paths:
        with Path(source).open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                if not isinstance(row.get("text"), str):
                    raise ValueError("raw JSONL rows require a string text field")
                digest.update(line)
                size += len(line)
                rows += 1
                batch.append(row["text"])
                if len(batch) == batch_size:
                    yield batch, {"bytes": size, "rows": rows, "sha256": digest.hexdigest()}
                    batch = []
    if batch:
        yield batch, {"bytes": size, "rows": rows, "sha256": digest.hexdigest()}


def write_split(source, output, tokenizer, spec, *, tokens, batch_size):
    """Append one explicit model EOS per document; truncate only the final document to exact token count."""
    if ((tokens is not None and (type(tokens) is not int or tokens <= 0))
            or type(batch_size) is not int or batch_size <= 0):
        raise ValueError("token and batch bounds must be positive integers")
    output = Path(output)
    partial = output.with_suffix(output.suffix + ".partial")
    if output.exists():
        raise FileExistsError(output)
    count = documents = 0
    truncated = False
    digest = hashlib.sha256()
    with partial.open("xb") as stream:
        for texts, consumed in document_batches(source, batch_size):
            encoded = tokenizer(texts, add_special_tokens=False, return_attention_mask=False,
                                return_token_type_ids=False)["input_ids"]
            if len(encoded) != len(texts):
                raise ValueError("tokenizer returned the wrong number of documents")
            for ids in encoded:
                ids = list(ids) + [spec.eos_token_id]
                if any(type(value) is not int or value < 0 or value >= spec.vocab_size for value in ids):
                    raise ValueError("tokenizer emitted an out-of-vocabulary token")
                remaining = tokens - count if tokens is not None else len(ids)
                truncated = len(ids) > remaining
                values = array("i", ids[:remaining])
                if values.itemsize != 4:
                    raise RuntimeError("platform does not provide 32-bit integer arrays")
                if sys.byteorder != "little":
                    values.byteswap()
                block = values.tobytes()
                stream.write(block)
                digest.update(block)
                count += len(values)
                documents += 1
                if tokens is not None and count == tokens:
                    break
            if tokens is not None and count == tokens:
                break
        if (tokens is not None and count != tokens) or count == 0:
            raise ValueError(f"source exhausted after {count} tokens; requested {tokens}")
    partial.rename(output)
    return {"file": output.name, "tokens": count, "bytes": 4 * count,
            "sha256": digest.hexdigest(), "documents": documents,
            "final_document_truncated": truncated, "source_prefix_read": consumed}


def _worker_init(tokenizer_path, threads, model="qwen3.5-0.8b"):
    global _worker_tokenizer, _worker_spec
    _worker_spec = get_spec(model)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    from transformers import AutoTokenizer
    _worker_tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=False)


def _prepare_shard(task):
    source, raw_record, destination, tokenizer_sha256, batch_size = task
    destination = Path(destination)
    spec = globals().get("_worker_spec") or get_spec("qwen3.5-0.8b")
    identity = {"source": raw_record, "tokenizer_sha256": tokenizer_sha256, "eos_token_id": spec.eos_token_id}
    receipt_path = destination / "receipt.json"
    if destination.exists():
        receipt = json.loads(receipt_path.read_text())
        data = destination / "tokens.bin"
        if (receipt["identity"] != identity or data.stat().st_size != receipt["output"]["bytes"]
                or sha256(data) != receipt["output"]["sha256"]):
            raise ValueError("existing token shard differs from its receipt")
        return {**receipt["output"], "path": str(data), "receipt": str(receipt_path),
                "receipt_sha256": sha256(receipt_path), "reused": True}
    partial = destination.with_name("." + destination.name + ".partial-" + uuid.uuid4().hex)
    partial.mkdir(parents=True)
    started = time.perf_counter()
    result = write_split(source, partial / "tokens.bin", _worker_tokenizer, spec, tokens=None, batch_size=batch_size)
    prefix = result["source_prefix_read"]
    if prefix["bytes"] != raw_record["jsonl_bytes"] or prefix["sha256"] != raw_record["jsonl_sha256"]:
        raise ValueError("consumed raw shard differs from its checksum")
    receipt = {"identity": identity, "output": result, "seconds": time.perf_counter() - started}
    (partial / "receipt.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
    partial.rename(destination)
    return {**result, "path": str(destination / "tokens.bin"), "receipt": str(receipt_path),
            "receipt_sha256": sha256(receipt_path), "reused": False}


def write_parallel_split(paths, raw_records, output, tokenizer_path, tokenizer_sha256,
                         *, tokens, batch_size, workers, threads, model="qwen3.5-0.8b"):
    output = Path(output)
    receipt_path = output.with_suffix(".receipt.json")
    identity = {"tokens": tokens, "tokenizer_sha256": tokenizer_sha256,
                "raw_records_sha256": hashlib.sha256(json.dumps(raw_records, sort_keys=True).encode()).hexdigest()}
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        path = output if output.exists() else output.parent / receipt["temporary_file"]
        if (receipt["identity"] != identity or path.stat().st_size != 4 * tokens
                or sha256(path) != receipt["result"]["sha256"]):
            raise ValueError("existing completed split differs from its receipt")
        if path != output:
            path.rename(output)
        return receipt["result"]
    if output.exists():
        raise FileExistsError("completed token file has no preparation receipt")
    partial = output.with_name("." + output.name + ".partial-" + uuid.uuid4().hex)
    parts = output.parent / "parts" / output.stem
    parts.mkdir(parents=True, exist_ok=True)
    tasks = iter((str(path), row, str(parts / f"{index:06d}"), tokenizer_sha256, batch_size)
                 for index, (path, row) in enumerate(zip(paths, raw_records, strict=True)))
    digest, used, receipts = hashlib.sha256(), 0, []
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_worker_init, initargs=(str(tokenizer_path), threads, model))
    pending = deque()
    try:
        for _ in range(workers):
            task = next(tasks, None)
            if task is not None:
                pending.append(pool.submit(_prepare_shard, task))
        with partial.open("xb") as stream:
            while pending and used < tokens:
                result = pending.popleft().result()
                take = min(result["tokens"], tokens - used)
                remaining = take * 4
                with Path(result["path"]).open("rb") as source:
                    while remaining:
                        block = source.read(min(8 << 20, remaining))
                        if not block:
                            raise ValueError("token shard ended before its receipt")
                        stream.write(block)
                        digest.update(block)
                        remaining -= len(block)
                used += take
                receipts.append({"file": str(Path(result["receipt"]).relative_to(output.parent)),
                                 "sha256": result["receipt_sha256"], "used_tokens": take})
                print(json.dumps({"event": "shard_merged", "split": output.stem,
                                  "shards": len(receipts), "tokens": used, "target": tokens,
                                  "reused": result["reused"]}), flush=True)
                if used < tokens:
                    task = next(tasks, None)
                    if task is not None:
                        pending.append(pool.submit(_prepare_shard, task))
        if used != tokens:
            raise ValueError(f"source exhausted after {used} tokens; requested {tokens}")
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
    result = {"file": output.name, "tokens": used, "bytes": used * 4,
              "sha256": digest.hexdigest(), "source_shard_receipts": receipts}
    atomic_json(receipt_path, {"identity": identity, "result": result, "temporary_file": partial.name})
    partial.rename(output)
    return result


def write_bounded_split(paths, output, tokenizer, spec, *, tokens, batch_size, tokenizer_sha256):
    output = Path(output)
    receipt_path = output.with_suffix(".receipt.json")
    identity = {"tokens": tokens, "tokenizer_sha256": tokenizer_sha256}
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        path = output if output.exists() else output.parent / receipt["temporary_file"]
        if (receipt["identity"] != identity or path.stat().st_size != 4 * tokens
                or sha256(path) != receipt["result"]["sha256"]):
            raise ValueError("existing bounded split differs from its receipt")
        if path != output:
            path.rename(output)
        return receipt["result"]
    if output.exists():
        raise FileExistsError("completed token file has no preparation receipt")
    temporary = output.with_name("." + output.name + ".ready-" + uuid.uuid4().hex)
    result = write_split(paths, temporary, tokenizer, spec, tokens=tokens, batch_size=batch_size)
    result["file"] = output.name
    atomic_json(receipt_path, {"identity": identity, "result": result, "temporary_file": temporary.name})
    temporary.rename(output)
    return result


def tokenizer_metadata(tokenizer, directory, spec):
    vocab = tokenizer.get_vocab()
    if (not vocab or spec.eos_token_id not in vocab.values() or min(vocab.values()) < 0
            or {i for i in vocab.values() if i >= spec.vocab_size} != set(spec.unembedded_token_ids)):
        raise ValueError("tokenizer vocabulary differs from the model specification")
    tokenizer.save_pretrained(directory)
    files = [{"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
             for path in sorted(Path(directory).iterdir()) if path.is_file()]
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"name": spec.hf_model_id, "revision": spec.hf_revision,
            "eos_token_id": spec.eos_token_id, "vocab_size": spec.vocab_size,
            **({"unembedded_token_ids": list(spec.unembedded_token_ids)} if spec.unembedded_token_ids else {}),
            "sha256": fingerprint, "files": files, "pretrained_weights_downloaded": False}


def _tokenize_command(args):
    if min(args.train_tokens, args.validation_tokens, args.batch_size, args.workers, args.tokenizer_threads) <= 0:
        raise ValueError("token and batch bounds must be positive")
    args.raw_root, args.output_root = args.raw_root.resolve(), args.output_root.resolve()
    if (args.output_root.exists() and not args.resume) or args.output_root.is_relative_to(args.raw_root):
        raise ValueError("output must be a new directory outside the raw corpus")
    source = raw_sources(args.raw_root, verify_hashes=args.verify_source_hashes)
    raw_manifest = json.loads((args.raw_root / "manifest.json").read_text())
    spec = get_spec(args.model)
    contract = {"raw_manifest_sha256": source["raw_manifest_sha256"], "model": spec.name,
                "tokenizer_revision": spec.hf_revision, "train_tokens": args.train_tokens,
                "validation_tokens": args.validation_tokens, "batch_size": args.batch_size,
                "append_eos": spec.eos_token_id, "token_format": "int32-le"}
    contract_path = args.output_root / "preparation.json"
    metadata_path = args.output_root / "tokenizer-metadata.json"
    tokenizer = None
    if args.resume:
        if json.loads(contract_path.read_text()) != contract:
            raise ValueError("existing preparation contract differs")
        metadata = json.loads(metadata_path.read_text())
        for row in metadata["files"]:
            path = args.output_root / "tokenizer" / row["file"]
            if path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
                raise ValueError("saved tokenizer differs from its receipt")
        if (args.output_root / "manifest.json").exists():
            print(json.dumps({"event": "data_already_ready", "manifest_sha256": sha256(args.output_root / "manifest.json")}), flush=True)
            return
    else:
        args.output_root.mkdir(parents=True)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(spec.hf_model_id, revision=spec.hf_revision,
                                                  cache_dir=args.cache_dir, trust_remote_code=False)
        metadata = tokenizer_metadata(tokenizer, args.output_root / "tokenizer", spec)
        metadata_path.write_text(json.dumps(metadata, sort_keys=True) + "\n")
        contract_path.write_text(json.dumps(contract, sort_keys=True) + "\n")
    if args.workers == 1 and tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.output_root / "tokenizer", local_files_only=True, trust_remote_code=False)
    splits = {}
    for split, tokens in (("train", args.train_tokens), ("validation", args.validation_tokens)):
        paths, raw_records = split_inputs(args.raw_root, raw_manifest, split)
        if args.workers > 1 and split == "train":
            splits[split] = write_parallel_split(paths, raw_records, args.output_root / (split + ".bin"),
                args.output_root / "tokenizer", metadata["sha256"], tokens=tokens,
                batch_size=args.batch_size, workers=args.workers, threads=args.tokenizer_threads, model=spec.name)
        else:
            if tokenizer is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(args.output_root / "tokenizer", local_files_only=True, trust_remote_code=False)
            splits[split] = write_bounded_split(paths, args.output_root / (split + ".bin"), tokenizer, spec,
                tokens=tokens, batch_size=args.batch_size, tokenizer_sha256=metadata["sha256"])
        print(json.dumps({"event": "split_ready", "split": split, **splits[split]}), flush=True)
    manifest = {"schema_version": 1, "model": spec.name, "token_format": "int32-le",
                "append_eos": True, "tokenizer": metadata, "splits": splits,
                "train_validation_source_files_disjoint": True, "source": source,
                "preparation": {"workers": args.workers, "tokenizer_threads": args.tokenizer_threads,
                                "shard_parts_retained": args.workers > 1},
                "document_order": "original split order; explicit model EOS; truncate final document to exact token bound",
                "packages": {name: importlib.metadata.version(name) for name in ("transformers", "tokenizers")}}
    with (args.output_root / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"event": "data_ready", "manifest_sha256": sha256(args.output_root / "manifest.json")}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch-dclm", help="Download pinned DCLM-Baseline shards from Hugging Face")
    fetch.add_argument("--output-root", type=Path, required=True)
    fetch.add_argument("--train-files", type=int, default=512)
    fetch.add_argument("--validation-files", type=int, default=8)
    fetch.add_argument("--cache-dir", type=Path)

    tok = sub.add_parser("tokenize", help="Tokenize raw JSONL shards into int32-le .bin files")
    tok.add_argument("--raw-root", type=Path, required=True)
    tok.add_argument("--output-root", type=Path, required=True)
    tok.add_argument("--model", default="qwen3.5-0.8b")
    tok.add_argument("--train-tokens", type=int, required=True)
    tok.add_argument("--validation-tokens", type=int, required=True)
    tok.add_argument("--batch-size", type=int, default=64)
    tok.add_argument("--workers", type=int, default=1)
    tok.add_argument("--tokenizer-threads", type=int, default=2)
    tok.add_argument("--resume", action="store_true")
    tok.add_argument("--cache-dir", type=Path)
    tok.add_argument("--verify-source-hashes", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "fetch-dclm":
        fetch_dclm(args.output_root, train_files=args.train_files, validation_files=args.validation_files,
                   cache_dir=args.cache_dir)
    else:
        _tokenize_command(args)


if __name__ == "__main__":
    main()
