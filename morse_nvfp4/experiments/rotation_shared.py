"""Best-of-K rotation search when one rotation must be shared across R rows, plus a bias battery at K = 8.

In a GEMM, the rotation of one 128-wide contraction block multiplies both operands, so one choice serves every row of
that block. Here R Gaussian rows share each of K candidate Haar(64) x 2 rotations and the block keeps the rotation with
the lowest total error over its R rows (Morse-4d, own dither per row). R = 1 matches per-row rotation search.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..evidence import atomic_json


def encode(x, k, generator, rule=None):
    """x [blocks, rows, 128]: each block picks one of k rotations by its total squared error over its rows."""
    import torch
    from .. import morse
    from . import morse_bridge as mb

    if rule is None:
        rule = mb.offsets_rule(mb.OFFSETS_4D)
    b, r, _ = x.shape
    haar = morse.rotations(b * k, x.device, generator, 64).reshape(b, k, 128, 128)
    u = torch.rand((b, k, r, 1, 1), generator=generator, device=x.device)
    rotated = torch.einsum("bri,bkij->bkrj", x, haar)
    y = rotated.reshape(b, k, r, 8, mb.GROUP) * torch.exp2(-u)
    q, scale = rule(y)
    decoded = (q * scale[..., None] * torch.exp2(u)).reshape(b, k, r, 128)
    pick = (decoded - rotated).square().sum((-1, -2)).argmin(1)
    index = torch.arange(b, device=x.device)
    return torch.einsum("brj,bij->bri", decoded[index, pick], haar[index, pick])


def run(
    *,
    counts=(1, 8),
    row_counts=(1, 16, 256, 4096),
    elements=1 << 21,
    battery_draws=1 << 17,
    battery_chunk=512,
    seed=2050,
    device="cpu",
):
    import torch
    from . import morse_bridge as mb
    from .morse_check import _Moments

    rule = mb.offsets_rule(mb.OFFSETS_4D)
    generator = torch.Generator(device=device).manual_seed(seed)
    result = {"mse_x1e3": {}, "constant": {}}
    for k in counts:
        for rows in row_counts:
            sums = mb._Sums()
            blocks = max(1, min(4096 // k, elements // (128 * rows)))
            done = 0
            while done < elements:
                x = torch.randn((max(1, blocks // max(1, rows // 64)), rows, 128), generator=generator, device=device)
                sums.add(x, encode(x, k, generator, rule=rule))
                done += x.numel()
            r = sums.result()
            result["mse_x1e3"][f"K{k}_rows{rows}"] = r["mse_x1e3"]
            result["constant"][f"K{k}_rows{rows}"] = r["constant"]
    if f"K{max(counts)}_rows1" in result["constant"]:
        k_max = max(counts)
        constant = result["constant"][f"K{k_max}_rows1"]
        inputs = mb.battery_inputs(generator, device=device)
        chunk = min(battery_chunk, battery_draws)
        moments = {name: _Moments(x) for name, x in inputs.items()}
        for _ in range(max(1, battery_draws // chunk)):
            for name, x in inputs.items():
                moments[name].add(encode(x.expand(chunk, 1, -1).contiguous(), k_max, generator, rule=rule)[:, 0] / constant)
        result[f"battery_K{k_max}_rows1"] = {name: m.result() for name, m in moments.items()}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--elements", type=int, default=1 << 21)
    parser.add_argument("--battery-draws", type=int, default=1 << 17)
    parser.add_argument("--seed", type=int, default=2050)
    args = parser.parse_args(argv)
    result = run(elements=args.elements, battery_draws=args.battery_draws, seed=args.seed, device=args.device)
    atomic_json(args.output, result)
    print(json.dumps({"output": str(args.output), "mse_x1e3": result["mse_x1e3"]}, indent=2))


if __name__ == "__main__":
    main()
