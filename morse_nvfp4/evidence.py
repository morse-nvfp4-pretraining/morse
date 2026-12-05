"""Content receipts, tensor fingerprinting, RNG preservation, and distributed utilities."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import statistics

HASH_THREADS = 6


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _sha256(tensor):
    """SHA-256 of a tensor's exact bytes (copy and hash run concurrently under ThreadPoolExecutor)."""
    import torch
    return hashlib.sha256(tensor.contiguous().cpu().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def settled(value):
    """Resolve Futures returned by canonical(..., submit=pool.submit)."""
    if isinstance(value, Future):
        return value.result()
    if isinstance(value, dict):
        return {key: settled(item) for key, item in value.items()}
    if isinstance(value, list):
        return [settled(item) for item in value]
    return value


def canonical(value, submit=None):
    """Hash dtype, shape, and exact bytes recursively without retaining tensors."""
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        value = value.detach()
        return {"dtype": str(value.dtype), "shape": list(value.shape),
                "sha256": submit(_sha256, value) if submit else _sha256(value)}
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "shape": list(value.shape),
                "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
    if isinstance(value, np.generic):
        return canonical(value.item())
    if isinstance(value, dict):
        return {str(k): canonical(v, submit) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [canonical(v, submit) for v in value]
    if isinstance(value, io.BytesIO):
        value = value.getvalue()
    if isinstance(value, (bytes, bytearray)):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest()}
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("nonfinite evidence scalar")
        return value
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.Generator):
        return canonical(value.get_state())
    raise TypeError(f"unsupported evidence value: {type(value)}")


def fingerprint(value):
    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True).encode()).hexdigest()


def bare_name(name):
    while name.startswith("module."):
        name = name[7:]
    return name


def gather(value):
    import torch
    if not torch.distributed.is_initialized():
        return [value]
    records = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(records, value)
    return records


@contextmanager
def preserve_rng():
    import numpy as np
    import torch
    from megatron.core.tensor_parallel import get_cuda_rng_tracker

    tracker = get_cuda_rng_tracker(use_te_rng_tracker=False)
    states = tracker.get_states()
    generators = {name: state.get_state() for name, state in states.items() if isinstance(state, torch.Generator)}
    saved = (random.getstate(), deepcopy(np.random.get_state()), torch.get_rng_state().clone(),
             [state.clone() for state in torch.cuda.get_rng_state_all()],
             {name: deepcopy(state) for name, state in states.items() if name not in generators})
    try:
        yield
    finally:
        random.setstate(saved[0])
        np.random.set_state(saved[1])
        torch.set_rng_state(saved[2])
        torch.cuda.set_rng_state_all(saved[3])
        live = tracker.get_states()
        if set(live) != set(states):
            raise RuntimeError("the RNG tracker's states changed during a preserved scope")
        for name, state in generators.items():
            live[name].set_state(state)
        tracker.set_states({**live, **saved[4]})


def state_snapshot(context, masters):
    import numpy as np
    import torch
    from megatron.core.tensor_parallel import get_cuda_rng_tracker

    chunk = context.model[0]
    buffers = {bare_name(f"{name}.{key}"): value for name, module in chunk.named_modules()
               for key, value in module._buffers.items()
               if value is not None and key not in module._non_persistent_buffers_set}
    with ThreadPoolExecutor(HASH_THREADS) as pool:
        model = canonical({bare_name(n): p for n, p in chunk.named_parameters()}, pool.submit)
        optimizer = canonical(context.optimizer.state_dict(), pool.submit)
    return {"step": int(context.state.train_state.step),
            "consumed_train_samples": int(context.state.train_state.consumed_train_samples),
            "model": settled(model),
            "model_buffers": canonical(buffers), "masters": masters,
            "optimizer": settled(optimizer),
            "scheduler": canonical(context.scheduler.state_dict()),
            "rng": canonical({"python": random.getstate(), "numpy": np.random.get_state(),
                              "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                              "megatron": get_cuda_rng_tracker(use_te_rng_tracker=False).get_states()})}


def data_parallel_size(config):
    """Data-parallel world size (defaults to 4 GPUs as used in the paper's 1B runs)."""
    return config.get("data_parallel_size", 4)


def world_size(config):
    return data_parallel_size(config)


def data_parallel_rank(rank, config):
    return rank


def timing_summary(ranks, config):
    """Report synchronized whole-window rates and descriptive callback timings."""
    warmup, measured = config["warmup_updates"], config["measured_updates"]
    expected = list(range(warmup + 1, warmup + measured + 1))
    size = world_size(config)
    if len(ranks) != size or {r["rank"] for r in ranks} != set(range(size)):
        raise ValueError("missing data parallel rank")
    for rank in ranks:
        rows = rank["measured_rows"]
        if [r["step"] for r in rows] != expected or any(
                r["skipped"] or not math.isfinite(r["seconds"]) or r["seconds"] <= 0
                or not all(math.isfinite(v) for v in r["losses"].values()) for r in rows):
            raise ValueError("incomplete, skipped or nonfinite measured window")
        if not math.isfinite(rank["window_seconds"]) or rank["window_seconds"] <= 0:
            raise ValueError("invalid measured window duration")
    times = [max(r["measured_rows"][i]["seconds"] for r in ranks) for i in range(measured)]
    window = max(r["window_seconds"] for r in ranks)
    tokens = config["global_batch_size"] * config["sequence_length"]
    return {"passed": True,
            "data": ("prepared real-text token windows" if "dataset_manifest" in config
                     else "deterministic MockGPTDataset"),
            "measured_updates": measured, "tokens_per_update": tokens,
            "median_rank_max_callback_seconds": statistics.median(times),
            "p90_rank_max_callback_seconds": sorted(times)[math.ceil(.9 * measured) - 1],
            "max_rank_window_seconds": window,
            "tokens_per_second": measured * tokens / window,
            "tokens_per_second_per_gpu": measured * tokens / window / size,
            "peak_allocated_bytes": max(r["memory"]["peak_allocated_bytes"] for r in ranks),
            "peak_reserved_bytes": max(r["memory"]["peak_reserved_bytes"] for r in ranks)}
