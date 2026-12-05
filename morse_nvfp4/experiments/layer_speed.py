"""Dense linear-layer speed on a Blackwell GPU: forward + backward per method against BF16.

Times one decoder block's four projections of Llama-3.2-1B and Llama-3.1-8B / -70B / -405B
(TE LayerNormLinear for QKV and FC1, TE Linear for output projection and FC2; FP32 main_grad)
at 16,384 tokens per microbatch (4 microbatches per update by default).

Arms:
  bf16      BF16 baseline
  mxfp8     TE MXFP8BlockScaling
  nvfp4     TE NVFP4BlockScaling (weights cached after the first microbatch)
  quartet2  Native Quartet II defaults
  morse_4d  Morse-4d forward and backward, weights encoded once per update
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

from ..evidence import atomic_json

TOKENS, MICROBATCHES, UPDATES = 16384, 4, 3
# One decoder block's projections, weight (out, in): fused QKV, attention output, fused gate+up, down.
DENSE = {
    "llama3.2-1b": {
        "linear_qkv": (3072, 2048), "linear_proj": (2048, 2048),
        "linear_fc1": (16384, 2048), "linear_fc2": (2048, 8192),
    },
    "llama3.1-8b": {
        "linear_qkv": (6144, 4096), "linear_proj": (4096, 4096),
        "linear_fc1": (28672, 4096), "linear_fc2": (4096, 14336),
    },
    "llama3.1-70b": {
        "linear_qkv": (10240, 8192), "linear_proj": (8192, 8192),
        "linear_fc1": (57344, 8192), "linear_fc2": (8192, 28672),
    },
    "llama3.1-405b": {
        "linear_qkv": (18432, 16384), "linear_proj": (16384, 16384),
        "linear_fc1": (106496, 16384), "linear_fc2": (16384, 53248),
    },
}
DENSE_ARMS = ("bf16", "mxfp8", "nvfp4", "quartet2", "morse_4d")
GEMM_KERNEL = re.compile(r"gemm|nvjet|xmma", re.IGNORECASE)
NOT_GEMM = re.compile(r"quantiz|morse|hadamard|amax|norm", re.IGNORECASE)


def module_name(projection):
    """Megatron's name for a block projection (the adapters bind by these names)."""
    part = "self_attention" if projection in ("linear_qkv", "linear_proj") else "mlp"
    return f"decoder.layers.0.{part}.{projection}"


def is_gemm(kernel):
    return bool(GEMM_KERNEL.search(kernel)) and not NOT_GEMM.search(kernel)


def gpu_state():
    query = "clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active"
    try:
        return subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            text=True, timeout=30,
        ).strip()
    except Exception as error:
        return repr(error)


def kernels(prof, calls):
    """Per-call device time of GEMM kernels and of all kernels, plus the kernel table."""
    import torch
    table = []
    for event in prof.key_averages():
        if getattr(event, "device_type", None) != torch.autograd.DeviceType.CUDA:
            continue
        us = getattr(event, "self_device_time_total", None)
        if us is None:
            us = getattr(event, "self_cuda_time_total", 0)
        table.append({
            "kernel": event.key[:160],
            "count": event.count,
            "ms": us / 1e3 / calls,
            "gemm": is_gemm(event.key),
        })
    table.sort(key=lambda row: -row["ms"])
    return {
        "gemm_ms": sum(r["ms"] for r in table if r["gemm"]),
        "kernel_ms": sum(r["ms"] for r in table),
        "kernels": table[:40],
    }


def recipe(arm):
    from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling
    return None if arm == "bf16" else MXFP8BlockScaling() if arm == "mxfp8" else NVFP4BlockScaling()


def adapter_scope(arm):
    if arm == "quartet2":
        from ..ablation import quartet2_ablation_runtime
        return quartet2_ablation_runtime()
    if arm == "morse_4d":
        from ..ablation import quartet2_ablation_runtime
        return quartet2_ablation_runtime(backward="morse_4d", forward="morse_4d", weight_cache="per_update")
    return nullcontext()


def dense_arm(arm, name, shape, seed, microbatches=MICROBATCHES, updates=UPDATES):
    """One projection under one arm: fresh module and inputs from the same seed."""
    import torch
    import transformer_engine.pytorch as te
    from ..quartet2 import _has_layernorm

    n, k = shape
    torch.manual_seed(seed)
    options = dict(bias=False, params_dtype=torch.bfloat16, device="cuda", fuse_wgrad_accumulation=True)
    layer = (
        te.LayerNormLinear(k, n, normalization="RMSNorm", **options)
        if _has_layernorm(name)
        else te.Linear(k, n, **options)
    )
    layer.weight.main_grad = torch.zeros(n, k, dtype=torch.float32, device="cuda")
    x = torch.randn(TOKENS, k, device="cuda").bfloat16().requires_grad_()
    g = (torch.randn(TOKENS, n, device="cuda") * 1e-3).bfloat16()
    fp = recipe(arm)
    row = {"arm": arm, "module": name, "weight": [n, k], "tokens": TOKENS, "microbatches": microbatches}
    try:
        with adapter_scope(arm) as adapter:
            if adapter is not None:
                adapter.bind_modules({name: layer}, {name: (n, k)}, tokens=TOKENS)
                adapter.set_proof_enabled(False)

            def update(step):
                if adapter is not None:
                    adapter.begin_update()
                for m in range(microbatches):
                    first = None if adapter is not None or fp is None else m == 0
                    with te.fp8_autocast(enabled=fp is not None, fp8_recipe=fp):
                        y = layer(x, is_first_microbatch=first)
                    y.backward(g)
                if adapter is not None:
                    adapter.end_update(step=step)

            update(1)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            walls = []
            for step in range(2, 2 + updates):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                update(step)
                end.record()
                torch.cuda.synchronize()
                walls.append(start.elapsed_time(end) / microbatches)
            row["peak_extra_bytes"] = torch.cuda.max_memory_allocated() - base
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                update(2 + updates)
                torch.cuda.synchronize()
            row.update(wall_ms=statistics.median(walls), wall_ms_all=walls, **kernels(prof, microbatches))
    except Exception as error:
        row["error"] = repr(error)[:600]
    finally:
        del layer, x, g
        torch.cuda.empty_cache()
    return row


def dense(out, models, rounds=1, **timing):
    rows = []
    for model in models:
        if model not in DENSE:
            raise ValueError(f"unsupported model {model!r}; expected one of {tuple(DENSE)}")
        for index, (projection, shape) in enumerate(DENSE[model].items()):
            for round_ in range(rounds):
                order = DENSE_ARMS[round_ % len(DENSE_ARMS):] + DENSE_ARMS[:round_ % len(DENSE_ARMS)]
                for arm in order:
                    row = dense_arm(arm, module_name(projection), shape, seed=1000 * index + 7, **timing)
                    row.update(model=model, round=round_)
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items() if k != "kernels"}), flush=True)
            atomic_json(out / "dense.json", {"rows": rows, "gpu": gpu_state()})
    return {"rows": rows, "gpu": gpu_state()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", default="llama3.1-8b,llama3.1-70b,llama3.1-405b")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--microbatches", type=int, default=MICROBATCHES)
    args = parser.parse_args(argv)
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("layer_speed requires a Blackwell (SM 10.0) CUDA GPU")
    import transformer_engine
    from .. import morse_cuda, morse_grouped_cuda

    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    status = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformer_engine": transformer_engine.__version__,
        "gpu_start": gpu_state(),
        "build": {
            "dense": {k: v for k, v in morse_cuda.build_info().items() if k != "source_sha256"},
            "grouped": morse_grouped_cuda.build_info(),
        },
        "tokens": TOKENS,
        "microbatches": args.microbatches,
        "updates": args.updates,
        "rounds": args.rounds,
        "models": models,
    }
    atomic_json(args.output / "status.json", status)
    begun = time.time()
    result = dense(args.output, models, rounds=args.rounds, updates=args.updates, microbatches=args.microbatches)
    failed = [r for r in result["rows"] if "error" in r]
    status.update({
        "status": "completed",
        "seconds": time.time() - begun,
        "rows": len(result["rows"]),
        "failed_rows": len(failed),
        "gpu_end": gpu_state(),
    })
    atomic_json(args.output / "status.json", status)


if __name__ == "__main__":
    main()
