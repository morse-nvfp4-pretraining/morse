"""Blackwell quickstart and verification script for Morse NVFP4.

Designed for an NVIDIA B200 / Blackwell GPU environment:
  1. Checks GPU architecture (`sm_100a` / compute capability 10.0).
  2. Verifies Morse-4d error and unbiasedness via `morse-bench` on the active device.
  3. On Blackwell (`sm_100a`), JIT-compiles the fused `tcgen05` Morse CUDA extension, checks
     numerical agreement against the PyTorch reference, and times a Llama-3.1 decoder block.

Usage:
    morse-b200-quickstart
    python -m morse_nvfp4.bench_b200 --models llama3.1-8b,llama3.1-70b,llama3.1-405b
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from . import bench, morse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="morse-b200-quickstart",
        description="Verify Morse-4d unbiasedness and (on Blackwell sm_100a) run fused CUDA B200 speed benchmark.",
    )
    parser.add_argument(
        "--models",
        default="llama3.1-8b,llama3.1-70b,llama3.1-405b",
        help="Comma-separated Llama-3.1 shapes to time on Blackwell (default: 8b,70b,405b).",
    )
    parser.add_argument("--rounds", type=int, default=2, help="Timing rounds per model on B200 (default: 2).")
    parser.add_argument("--draws", type=int, default=2048, help="Draws per shape for unbiasedness check.")
    parser.add_argument("--output", default="out/b200-quickstart", help="Directory for speed benchmark JSON output.")
    parser.add_argument("--skip-speed", action="store_true", help="Only run environment & unbiasedness checks.")
    args = parser.parse_args(argv)

    print("=== Morse NVFP4 Quickstart ===")
    has_cuda = torch.cuda.is_available()
    cap = torch.cuda.get_device_capability() if has_cuda else None
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "None (CPU)"
    print(f"PyTorch: {torch.__version__} | Device: {gpu_name} | Compute Capability: {cap}")

    # Step 1: Run static error & bias check on available hardware
    device = "cuda" if has_cuda else "cpu"
    t0 = time.perf_counter()
    shapes = bench.benchmark_shapes(device=device)
    summary = {
        name: bench.evaluate_encoder(bench.BUILTIN_ENCODERS[name], shapes, draws=args.draws, device=device)
        for name in ("morse-4d", "quartet2", "nvidia-sr")
    }
    print(f"\n[1/2] Static unbiasedness & error check ({args.draws} draws/shape, {time.perf_counter() - t0:.1f}s):")
    print(bench.format_table(summary))

    # Step 2: Blackwell sm_100a fused CUDA check & Llama-3.1 decoder-block speed
    if cap != (10, 0):
        print(
            "\n[2/2] Fused tcgen05 CUDA speed benchmark skipped: requires NVIDIA Blackwell (sm_100a, cc 10.0).\n"
            "      You can already use Morse-4d exact PyTorch simulation on this machine via:\n"
            "          from morse_nvfp4 import patch_linear\n"
            "          patch_linear(model, rule='4d')\n"
            "      To measure the B200 hardware speedup, run `morse-b200-quickstart` on a Blackwell GPU."
        )
        return 0

    from . import morse_grouped_cuda
    from .quartet2_native import decode

    print("\n[2/2] Compiling/loading fused Blackwell tcgen05 Morse CUDA extension...")
    t_compile = time.perf_counter()
    info = morse_grouped_cuda.build_info()
    print(f"      Loaded extension ({time.perf_counter() - t_compile:.1f}s): {info.get('binary_path', 'ok')}")

    # Numerical agreement check: fused forward kernel vs PyTorch reference
    g = torch.Generator(device="cuda").manual_seed(2026)
    x = torch.randn((256, 256), device="cuda", generator=g).bfloat16()
    ref = decode(morse.encode(x.float(), 0.0, rule="4d", constant=1.0, original_shape=x.shape))
    fused = decode(morse_grouped_cuda.dense_forward(x, rule="4d"))
    rel_diff = float((fused - ref).double().square().sum() / x.double().square().sum())
    print(f"      Forward kernel vs PyTorch reference relative squared difference: {rel_diff:.2e}")

    if args.skip_speed:
        return 0

    from .experiments import layer_speed

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"      Timing Llama-3.1 linear layers ({args.models}, {args.rounds} rounds) -> {out_dir}")
    layer_speed.main(["--output", str(out_dir), "--models", args.models, "--rounds", str(args.rounds)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
