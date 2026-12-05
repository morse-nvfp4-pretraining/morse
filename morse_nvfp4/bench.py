"""morse-bench: NVFP4 quantizer error & adversarial bias benchmark CLI.

Reproduces Table 1 (Gaussian one-encode MSE omega, GEMM error phi = (1 + omega)^2 - 1, and
distance above the unbiased blind NVFP4 floor phi_floor = 13.33e-3) and Table 2 (bias across
the five 128-value distributions: Gaussian, Student-t3, 40-sigma spike, 4-nonzero sparse, one-hot).

Usage:
    morse-bench
    morse-bench --draws 4096 --encoders morse-4d,morse-2d,quartet2,nvidia-sr,unbiased-sr
    morse-bench --encoder path/to/my_quant.py:encode --markdown
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Callable

import torch

from . import diagnostics, morse
from .quartet2_backward import _codes_rne, _values

BLOCK = 128
GROUP = 16
BIASED_FLOOR_OMEGA = 6.597e-3
FLOOR_OMEGA = BIASED_FLOOR_OMEGA / (1.0 - BIASED_FLOOR_OMEGA)       # 6.641e-3
FLOOR_PHI = (1.0 + FLOOR_OMEGA) ** 2 - 1.0                          # 13.326e-3 (~13.33e-3)
MS_EDEN_GRID = 6.0 / ((17.0 / 16.0) * 0.93)                         # Quartet II stretched E2M1 max


def benchmark_shapes(device: str = "cpu", seed: int = 2026) -> dict[str, torch.Tensor]:
    """Build the five unit-norm 128-value BF16 test vectors of Table 2."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    normal = lambda *shape: torch.randn(shape, generator=gen)
    t3 = normal(BLOCK) / (normal(3, BLOCK).square().sum(0) / 3.0).sqrt()
    spike = normal(BLOCK)
    spike[17] = 40.0
    sparse = torch.zeros(BLOCK)
    sparse[torch.randperm(BLOCK, generator=gen)[:4]] = normal(4)
    onehot = torch.zeros(BLOCK)
    onehot[5] = 1.0

    raw = {
        "gaussian": normal(BLOCK),
        "student_t3": t3,
        "spike_40sigma": spike,
        "sparse4": sparse,
        "onehot": onehot,
    }
    return {k: (v / v.norm()).bfloat16().float().to(device) for k, v in raw.items()}


# ------------------------------------------------------------------ Built-in encoders
# Encoders take ``x`` of shape ``(B, 128)`` FP32, ``generator``, and optional ``tensor_wide`` flag:
# - ``tensor_wide=True`` (Table 1 Gaussian error): entire (B, 128) matrix shares one tensor scale.
# - ``tensor_wide=False`` (Table 2 bias battery): each 128-value row is an independent draw/tensor.

def _morse_encoder(rule: str, *, rotation_block: int = 64):
    const = morse.CONSTANTS[rule]

    def encode(x: torch.Tensor, generator: torch.Generator, *, tensor_wide: bool = False) -> torch.Tensor:
        b = x.shape[0]
        blocks = BLOCK // rotation_block
        if tensor_wide:
            q = morse.haar(blocks, device=x.device, generator=generator, size=rotation_block)
            rot = torch.einsum("bni,nij->bnj", x.reshape(b, blocks, rotation_block), q).reshape(b, BLOCK)
            u = torch.rand(1, device=x.device, generator=generator).expand(b)
            decoded = morse.dequantize_rows(rot, u, rule) / const
            return torch.einsum("bnj,nij->bni", decoded.reshape(b, blocks, rotation_block), q).reshape(b, BLOCK)
        q = morse.haar(b * blocks, device=x.device, generator=generator, size=rotation_block)
        q = q.reshape(b, blocks, rotation_block, rotation_block)
        rot = torch.einsum("bni,bnij->bnj", x.reshape(b, blocks, rotation_block), q).reshape(b, BLOCK)
        u = torch.rand(b, device=x.device, generator=generator)
        decoded = morse.dequantize_rows(rot, u, rule) / const
        return torch.einsum("bnj,bnij->bni", decoded.reshape(b, blocks, rotation_block), q).reshape(b, BLOCK)

    return encode


def _e4m3_sr(v: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Stochastic rounding to float8_e4m3fn on non-negative tensor in [0, 448]."""
    clamped = v.clamp(0.0, 448.0)
    exp = torch.where(
        clamped >= 2.0 ** -6,
        torch.floor(torch.log2(clamped.clamp_min(2.0 ** -6))),
        torch.full_like(clamped, -6.0),
    )
    step = torch.exp2(exp - 3.0)
    lo = torch.floor(clamped / step) * step
    hi = (lo + step).clamp_max(448.0)
    prob = torch.where(hi > lo, (clamped - lo) / (hi - lo).clamp_min(1e-30), torch.zeros_like(clamped))
    draw = torch.rand(clamped.shape, device=clamped.device, generator=generator)
    return torch.where(draw < prob, hi, lo).to(torch.float8_e4m3fn).float()


def _quartet2_encoder(x: torch.Tensor, generator: torch.Generator, *, tensor_wide: bool = False) -> torch.Tensor:
    """Reference Quartet II (MS-EDEN): RHT-128, truncated-M4 amax/GRID, nearest E2M1, BF16 correction, SR E4M3."""
    b = x.shape[0]
    h = diagnostics.hadamard(BLOCK).to(device=x.device, dtype=torch.float32)
    if tensor_wide:
        signs = torch.randint(0, 2, (1, BLOCK), device=x.device, generator=generator).float() * 2.0 - 1.0
    else:
        signs = torch.randint(0, 2, (b, BLOCK), device=x.device, generator=generator).float() * 2.0 - 1.0
    y = (x * signs) @ h
    yg = y.reshape(b, BLOCK // GROUP, GROUP)
    gm = yg.abs().amax(dim=-1)
    raw = gm / MS_EDEN_GRID
    bits = raw.contiguous().view(torch.int32) & (~0x7FFFF)
    s0 = bits.view(torch.float32)
    s0 = torch.where(s0 < 1.17549435e-38, torch.zeros_like(s0), s0)
    inv_s0 = torch.where(s0 > 0, torch.reciprocal(s0.clamp_min(1e-38)), torch.zeros_like(s0))
    v = yg * inv_s0.unsqueeze(-1)
    q = _values(_codes_rne(v))
    vv = v.square().sum(dim=-1)
    vq = (v * q).sum(dim=-1)
    corr = torch.where(vq == 0, torch.ones_like(vq), vv / torch.where(vq == 0, torch.ones_like(vq), vq))
    sc = (s0 * corr).bfloat16().float()
    max_sc = sc.amax().clamp_min(1e-30) if tensor_wide else sc.amax(dim=-1, keepdim=True).clamp_min(1e-30)
    gscale = max_sc / 256.0
    sc_q = _e4m3_sr(sc / gscale, generator) * gscale
    dec = (q * sc_q.unsqueeze(-1)).reshape(b, BLOCK)
    return (dec @ h) * signs


def _nvidia_nvfp4(
    x: torch.Tensor,
    generator: torch.Generator,
    *,
    stochastic: bool,
    round_up_scale: bool = False,
    tensor_wide: bool = False,
) -> torch.Tensor:
    amax = x.abs().amax().clamp_min(1e-30) if tensor_wide else x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    encode = (448.0 * 6.0) / amax
    xg = x.reshape(x.shape[0], BLOCK // GROUP, GROUP)
    gm = xg.abs().amax(dim=-1)
    target = (gm / 6.0 * encode).clamp_max(448.0)
    sc = target.to(torch.float8_e4m3fn).float()
    if round_up_scale:
        needs_up = (sc < target) & (sc < 448.0)
        exp = torch.where(
            sc >= 2.0 ** -6,
            torch.floor(torch.log2(sc.clamp_min(2.0 ** -6))),
            torch.full_like(sc, -6.0),
        )
        step = torch.exp2(exp - 3.0)
        sc = torch.where(needs_up, (sc + step).clamp_max(448.0).to(torch.float8_e4m3fn).float(), sc)
    dec = (sc / encode).repeat_interleave(GROUP, dim=1)
    y = torch.where(dec > 0, x / torch.where(dec > 0, dec, torch.ones_like(dec)), torch.zeros_like(x))
    return diagnostics.e2m1(y, stochastic=stochastic, generator=generator) * dec


def _nvidia_sr_encoder(x: torch.Tensor, generator: torch.Generator, *, tensor_wide: bool = False) -> torch.Tensor:
    return _nvidia_nvfp4(x, generator, stochastic=True, round_up_scale=False, tensor_wide=tensor_wide)


def _nvidia_rtn_encoder(x: torch.Tensor, generator: torch.Generator, *, tensor_wide: bool = False) -> torch.Tensor:
    return _nvidia_nvfp4(x, generator, stochastic=False, round_up_scale=False, tensor_wide=tensor_wide)


def _unbiased_sr_encoder(x: torch.Tensor, generator: torch.Generator, *, tensor_wide: bool = False) -> torch.Tensor:
    return _nvidia_nvfp4(x, generator, stochastic=True, round_up_scale=True, tensor_wide=tensor_wide)


BUILTIN_ENCODERS: dict[str, Callable] = {
    "morse-4d": _morse_encoder("4d"),
    "morse-2d": _morse_encoder("2d"),
    "morse-1d": _morse_encoder("1d"),
    "quartet2": _quartet2_encoder,
    "nvidia-sr": _nvidia_sr_encoder,
    "unbiased-sr": _unbiased_sr_encoder,
    "nvidia-rtn": _nvidia_rtn_encoder,
}


def load_custom_encoder(spec: str) -> tuple[str, Callable]:
    """Load a custom encoder specified as ``path/to/file.py:fn`` or ``package.module:fn``.

    Custom functions may take ``(x)`` or ``(x, generator)`` where ``x`` is ``(B, 128)`` FP32.
    """
    if ":" not in spec:
        raise ValueError(f"Custom encoder spec {spec!r} must have format 'file.py:func' or 'module:func'")
    target, fn_name = spec.rsplit(":", 1)
    path = Path(target)
    if path.suffix == ".py" or path.exists():
        mod_spec = importlib.util.spec_from_file_location("_morse_bench_custom", path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load module from {path}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        label = f"{path.stem}:{fn_name}"
    else:
        mod = importlib.import_module(target)
        label = f"{target}:{fn_name}"
    fn = getattr(mod, fn_name)

    def wrapped(x: torch.Tensor, generator: torch.Generator, *, tensor_wide: bool = False) -> torch.Tensor:
        try:
            return fn(x, generator)
        except TypeError:
            return fn(x)

    return label, wrapped


def _call_encoder(fn: Callable, x: torch.Tensor, generator: torch.Generator, *, tensor_wide: bool) -> torch.Tensor:
    try:
        return fn(x, generator, tensor_wide=tensor_wide)
    except TypeError:
        return fn(x, generator)


def evaluate_encoder(
    encode_fn: Callable,
    shapes: dict[str, torch.Tensor],
    *,
    draws: int = 2048,
    chunk: int = 256,
    gaussian_blocks: int = 4096,
    gaussian_trials: int = 8,
    device: str = "cpu",
    seed: int = 1234,
) -> dict:
    """Measure Table 1 Gaussian MSE (omega, phi, % above floor) and Table 2 noise-corrected bias."""
    gen = torch.Generator(device=device).manual_seed(seed)

    # 1. Table 1: Fresh Gaussian tensors (tensor-wide scale across gaussian_blocks * 8 groups)
    gauss_sq_err = 0.0
    gauss_sq_norm = 0.0
    for _ in range(gaussian_trials):
        x_g = torch.randn((gaussian_blocks, BLOCK), device=device, generator=gen)
        dec_g = _call_encoder(encode_fn, x_g, gen, tensor_wide=True).double()
        gauss_sq_err += float((dec_g - x_g.double()).square().sum())
        gauss_sq_norm += float(x_g.double().square().sum())
    gauss_omega = gauss_sq_err / gauss_sq_norm
    gauss_phi = (1.0 + gauss_omega) ** 2 - 1.0
    above_floor_pct = (gauss_phi / FLOOR_PHI - 1.0) * 100.0

    # 2. Table 2: Noise-corrected bias across the 5 canonical 128-value shapes
    per_shape: dict[str, dict[str, float]] = {}
    for name, x in shapes.items():
        norm = float(x.double().norm())
        norm_sq = norm * norm
        unit = x.double() / norm
        total = torch.zeros_like(x, dtype=torch.float64)
        sq_err_sum = 0.0
        sq_norm_sum = 0.0
        along_sum = 0.0
        along_sq_sum = 0.0
        n_done = 0

        while n_done < draws:
            take = min(chunk, draws - n_done)
            batch = x.unsqueeze(0).expand(take, -1).contiguous()
            dec = _call_encoder(encode_fn, batch, gen, tensor_wide=False).double()
            total += dec.sum(dim=0)
            sq_err_sum += float((dec - x.double()).square().sum())
            sq_norm_sum += float(dec.square().sum())
            along = dec @ unit
            along_sum += float(along.sum())
            along_sq_sum += float(along.square().sum())
            n_done += take

        mean = total / n_done
        rel_mse = (sq_err_sum / n_done) / norm_sq
        raw_bias_pct = float((mean - x.double()).norm()) / norm * 100.0

        mean_along = along_sum / n_done
        var_along = max(0.0, (along_sq_sum - n_done * mean_along * mean_along) / max(1, n_done - 1))
        trace_var = max(0.0, (sq_norm_sum - n_done * float(mean.square().sum())) / max(1, n_done - 1))
        along_bias = mean_along / norm - 1.0
        perp = mean - float(mean @ unit) * unit
        perp_sq_corr = max(0.0, float(perp.square().sum()) - max(0.0, (trace_var - var_along) / n_done))
        along_sq_corr = max(0.0, along_bias * along_bias - (var_along / n_done) / norm_sq)
        bias_corr_pct = math.sqrt(along_sq_corr + perp_sq_corr / norm_sq) * 100.0
        mc_se_pct = math.sqrt(trace_var / n_done) / norm * 100.0

        per_shape[name] = {
            "omega_e3": rel_mse * 1e3,
            "raw_bias_pct": raw_bias_pct,
            "bias_pct": bias_corr_pct,
            "mc_se_pct": mc_se_pct,
        }

    worst_bias_pct = max(v["bias_pct"] for v in per_shape.values())
    worst_shape = max(per_shape.items(), key=lambda kv: kv[1]["bias_pct"])[0]

    return {
        "draws": draws,
        "gaussian_omega_e3": gauss_omega * 1e3,
        "gaussian_phi_e3": gauss_phi * 1e3,
        "above_unbiased_floor_pct": above_floor_pct,
        "worst_bias_pct": worst_bias_pct,
        "worst_bias_shape": worst_shape,
        "shapes": per_shape,
    }


def format_table(results: dict[str, dict], *, markdown: bool = False) -> str:
    cols = [
        ("Encoder", 15),
        ("ω (1e-3)", 10),
        ("φ (1e-3)", 10),
        ("vs Floor", 10),
        ("Max Bias%", 10),
        ("Sparse4%", 9),
        ("Spike40σ%", 10),
        ("Student-t%", 10),
        ("OneHot%", 8),
    ]
    rows = [[
        "Unbiased Floor",
        f"{FLOOR_OMEGA * 1e3:.2f}",
        f"{FLOOR_PHI * 1e3:.2f}",
        "0.0%",
        "0.00%",
        "0.00%",
        "0.00%",
        "0.00%",
        "0.00%",
    ]]
    for name, res in results.items():
        s = res["shapes"]
        biased_ref = name in ("nvidia-sr", "nvidia-rtn")
        rows.append([
            name,
            f"{res['gaussian_omega_e3']:.2f}",
            "--" if biased_ref else f"{res['gaussian_phi_e3']:.2f}",
            "--" if biased_ref else f"{res['above_unbiased_floor_pct']:+.1f}%",
            f"{res['worst_bias_pct']:.2f}%",
            f"{s['sparse4']['bias_pct']:.2f}%",
            f"{s['spike_40sigma']['bias_pct']:.2f}%",
            f"{s['student_t3']['bias_pct']:.2f}%",
            f"{s['onehot']['bias_pct']:.2f}%",
        ])

    if markdown:
        header = "| " + " | ".join(c[0] for c in cols) + " |"
        sep = "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(cols))) + " |"
        body = ["| " + " | ".join(r) + " |" for r in rows]
        return "\n".join([header, sep, *body])

    header = "  ".join(f"{c[0]:<{c[1]}}" if i == 0 else f"{c[0]:>{c[1]}}" for i, c in enumerate(cols))
    rule = "-" * len(header)
    lines = [header, rule]
    for r in rows:
        lines.append("  ".join(f"{v:<{cols[i][1]}}" if i == 0 else f"{v:>{cols[i][1]}}" for i, v in enumerate(r)))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="morse-bench",
        description="NVFP4 quantizer error & adversarial bias benchmark (Tables 1 & 2).",
    )
    parser.add_argument(
        "--encoders",
        default="morse-4d,morse-2d,quartet2,nvidia-sr,unbiased-sr",
        help="Comma-separated built-in encoders (choices: " + ",".join(BUILTIN_ENCODERS) + ").",
    )
    parser.add_argument(
        "--encoder",
        action="append",
        default=[],
        help="Custom encoder to benchmark, as 'path/to/file.py:fn' or 'module:fn' (repeatable).",
    )
    parser.add_argument("--draws", type=int, default=2048, help="Monte Carlo draws per shape (default: 2048).")
    parser.add_argument("--chunk", type=int, default=256, help="Batch size per draw chunk (default: 256).")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Compute device.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument("--markdown", action="store_true", help="Print scorecard as a GitHub Markdown table.")
    parser.add_argument("--json", dest="json_out", default=None, help="Optional path to write full JSON results.")
    args = parser.parse_args(argv)

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    shapes = benchmark_shapes(device=device, seed=args.seed)

    selected: list[tuple[str, Callable]] = []
    if args.encoders.strip():
        for name in (s.strip() for s in args.encoders.split(",") if s.strip()):
            if name not in BUILTIN_ENCODERS:
                parser.error(f"Unknown built-in encoder {name!r}; choose from {', '.join(BUILTIN_ENCODERS)}")
            selected.append((name, BUILTIN_ENCODERS[name]))
    for spec in args.encoder:
        selected.append(load_custom_encoder(spec))

    if not selected:
        parser.error("No encoders selected")

    results: dict[str, dict] = {}
    for name, fn in selected:
        results[name] = evaluate_encoder(fn, shapes, draws=args.draws, chunk=args.chunk, device=device, seed=args.seed)

    print(f"morse-bench — NVFP4 Quantizer Benchmark ({args.draws} draws/shape, device={device})")
    print(f"Unbiased NVFP4 floor: omega = {FLOOR_OMEGA * 1e3:.2f}e-3, GEMM phi = {FLOOR_PHI * 1e3:.2f}e-3\n")
    print(format_table(results, markdown=args.markdown))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"device": device, "draws": args.draws, "results": results}, indent=2) + "\n")
        print(f"\nWrote JSON receipt to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
