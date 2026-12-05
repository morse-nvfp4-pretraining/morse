"""Static bridge from MS-EDEN to Morse-4d, the microscale-count sweep, least-squares microscales and rotation search.

Every encoder maps 16-groups, in units of the tensor-scale dither 2**U, to codes and one microscale per
group; the decode is codes * microscale * 2**U. A deterministic rule is unbiased over the Haar rotation and the dither
after dividing by its own constant c = E<y, Q(y)> / E||y||^2, measured here on Gaussian groups. Parts:
  bridge     MS-EDEN, then one change at a time: one dither and constant instead of stochastic rounding of each
             microscale, Haar instead of Hadamard, best of four microscales instead of corrected amax/6.07
  choices    other microscale choices in Morse's frame: amax/6.07 alone, Morse-1d, Morse-2d
  sweep      the best set of n E4M3 steps from the nearest amax/6 microscale, n = 1..8, and exhaustive
  closed     least squares: a fitted fifth candidate, round-and-refit, the exact continuous optimum rounded to E4M3
             (nearest, better of its two E4M3 neighbors, or exact best E4M3 across all intervals)
  rotations  the best of K Haar rotations per block, chosen by its own error
Gaussian groups and the bias battery run on any device; the captured gradient GEMMs require a Blackwell GPU.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import time
from pathlib import Path

from ..evidence import atomic_json
from .common import file_sha256, load_manifest, saved_forward_bf16

GROUP = 16
GRID = 6 / ((17 / 16) * .93)          # MS-EDEN's stretched E2M1 maximum
MS_EDEN_TENSOR_MAX = 256.             # MS-EDEN's tensor scale: largest corrected microscale / 256
MIDPOINTS = (.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)
WINDOW = tuple(range(-4, 9))          # E4M3 steps searched for the best sets
EXHAUSTIVE = tuple(range(-8, 17))
OFFSETS_4D = (-1, 0, 4, 5)


def _bits(value):
    import torch
    return value.contiguous().view(torch.int32)


def nearest_m3(value):
    """Non-negative FP32 rounded to 3 mantissa bits, nearest-even, unbounded exponent (E4M3 without range limits)."""
    from ..morse import _round_m3
    return _round_m3(value)


def truncated_m4(value):
    """MS-EDEN's temporary microscale: 4 mantissa bits, rounded toward zero; FP32 subnormals flush to zero."""
    import torch
    result = (_bits(value) & -(1 << 19)).view(torch.float32)
    return torch.where(result < 1.17549435e-38, 0., result)


def stochastic_m3(value, generator):
    """3-mantissa-bit stochastic rounding (the next grid point up with probability of the remainder)."""
    import torch
    bits = _bits(value)
    remainder = (bits & ((1 << 20) - 1)).float() / (1 << 20)
    up = torch.rand(value.shape, generator=generator, device=value.device) < remainder
    return ((bits & -(1 << 20)) + up.int() * (1 << 20)).view(torch.float32)


def steps(scale, offset):
    from ..morse import _steps
    return _steps(scale, offset)


def codes(y, scale):
    """Round-to-nearest E2M1 values (saturating at 6) of y / scale; zero microscales give zero codes."""
    import torch
    from ..quartet2_backward import _codes_rne, _values
    inverse = torch.where(scale > 0, torch.reciprocal(scale), 0.)
    return _values(_codes_rne(y * inverse[..., None]))


def best(y, candidates):
    """Codes and microscale of the candidate with the lowest squared error; ties keep the earlier candidate."""
    import torch
    chosen = None
    for scale in candidates:
        q = codes(y, scale)
        error = (y - q * scale[..., None]).square().sum(-1)
        if chosen is None:
            chosen = [q, scale, error]
        else:
            better = error < chosen[2]
            chosen = [
                torch.where(better[..., None], q, chosen[0]),
                torch.where(better, scale, chosen[1]),
                torch.where(better, error, chosen[2]),
            ]
    return chosen[0], chosen[1]


def _amax(y):
    return y.abs().amax(-1)


def _sixth(y):
    return nearest_m3(_amax(y) * (1 / 6))


def offsets_rule(offsets):
    def rule(y):
        sixth = _sixth(y)
        return best(y, [steps(sixth, offset) for offset in offsets])
    return rule


def _corrected(y, m4):
    """MS-EDEN's per-group correction <v, v> / <v, q> folded into the microscale, then stored in BF16."""
    import torch
    q = codes(y, m4)
    v = y * torch.where(m4 > 0, torch.reciprocal(m4), 0.)[..., None]
    xy, xx = (v * q).sum(-1), v.square().sum(-1)
    correction = torch.where(xy == 0, 1., xx / torch.where(xy == 0, 1., xy))
    return q, (m4 * correction).bfloat16().float()


def ms_eden(y):
    """Codes and BF16 corrected microscale before MS-EDEN's tensor step (stochastic E4M3 rounding at max / 256)."""
    return _corrected(y, truncated_m4(_amax(y) * (1 / GRID)))


def corrected_nearest(y):
    q, scale = ms_eden(y)
    return q, nearest_m3(scale)


def stretch(y):
    scale = nearest_m3(_amax(y) * (1 / GRID))
    return codes(y, scale), scale


def one(y):
    scale = _sixth(y)
    return codes(y, scale), scale


def two(y):
    return best(y, [_sixth(y), nearest_m3(_amax(y) * .25)])


def least_squares(y, q):
    """Closed-form microscale <|y|, q> / ||q||^2 for fixed codes (zero when every code is zero)."""
    import torch
    p, d = (y.abs() * q.abs()).sum(-1), q.square().sum(-1)
    return torch.where(d > 0, p / torch.where(d > 0, d, 1.), 0.)


def ls_extra(y):
    """Morse-4d plus a fifth candidate: the least-squares microscale of the best-of-4 codes, rounded to E4M3."""
    q, scale = offsets_rule(OFFSETS_4D)(y)
    return best(y, [scale, nearest_m3(least_squares(y, q))])


def refit(y, rounds=3):
    """Round and refit from amax / 6 (a local optimum), then round the microscale to E4M3 and re-round the codes."""
    scale = _amax(y) * (1 / 6)
    for _ in range(rounds):
        scale = least_squares(y, codes(y, scale))
    scale = nearest_m3(scale)
    return codes(y, scale), scale


def continuous_optimum(y, chunk=None):
    """Exact least-squares microscale over all positive reals across all piecewise-constant code intervals."""
    import torch
    shape = y.shape
    chunk = chunk or (1 << 18 if y.is_cuda else 1 << 13)
    flat = y.reshape(-1, GROUP)
    result = torch.empty(flat.shape[0], device=y.device)
    midpoints = flat.new_tensor(MIDPOINTS)
    for start in range(0, flat.shape[0], chunk):
        a = flat[start:start + chunk].abs()
        bounds = (a[:, :, None] / midpoints).reshape(a.shape[0], -1).sort(-1).values
        trial = torch.cat((bounds[:, :1] * .5, (bounds[:, 1:] + bounds[:, :-1]) * .5), -1)
        q = codes(a[:, None, :].expand(-1, trial.shape[1], -1), trial)
        p, d = (a[:, None, :] * q).sum(-1), q.square().sum(-1)
        score = torch.where(d > 0, p * p / torch.where(d > 0, d, 1.), -1.)
        pick = score.argmax(-1, keepdim=True)
        p, d = p.gather(-1, pick)[:, 0], d.gather(-1, pick)[:, 0]
        result[start:start + chunk] = torch.where(d > 0, p / torch.where(d > 0, d, 1.), 0.)
    return result.reshape(shape[:-1])


def ls_exact_rounded(y):
    scale = nearest_m3(continuous_optimum(y))
    return codes(y, scale), scale


def ls_exact_unrounded(y):
    """Not storable in NVFP4 (FP32 microscale): the lower bound of any per-group microscale choice."""
    scale = continuous_optimum(y)
    return codes(y, scale), scale


def ls_exact_neighbor(y):
    """Exact least-squares optimum, then the better of the E4M3 values just below and just above it."""
    import torch
    optimum = continuous_optimum(y)
    below = (_bits(optimum) & -(1 << 20)).view(torch.float32)
    return best(y, [below, torch.where(below < optimum, steps(below, 1), below)])


def ls_exact_e4m3(y, chunk=None):
    """Exact best E4M3 microscale over every interval of the piecewise-quadratic group error curve."""
    import torch
    shape = y.shape
    chunk = chunk or (1 << 16 if y.is_cuda else 1 << 10)
    flat = y.reshape(-1, GROUP)
    result = torch.empty(flat.shape[0], device=y.device)
    midpoints = flat.new_tensor(MIDPOINTS)
    for start in range(0, flat.shape[0], chunk):
        a = flat[start:start + chunk].abs()
        bounds = (a[:, :, None] / midpoints).reshape(a.shape[0], -1).sort(-1).values
        lo, hi = torch.cat((torch.zeros_like(bounds[:, :1]), bounds[:, :-1]), -1), bounds
        q = codes(a[:, None, :].expand(-1, hi.shape[1], -1), (lo + hi) * .5)
        p, d = (a[:, None, :] * q).sum(-1), q.square().sum(-1)
        vertex = torch.minimum(torch.maximum(p / torch.where(d > 0, d, 1.), lo), hi)
        below = (_bits(vertex) & -(1 << 20)).view(torch.float32)
        candidates = torch.cat((below, torch.where(below < vertex, steps(below, 1), below)), -1)
        decoded = codes(a[:, None, :].expand(-1, candidates.shape[1], -1), candidates) * candidates[..., None]
        error = (a[:, None, :] - decoded).square().sum(-1)
        result[start:start + chunk] = candidates.gather(-1, error.argmin(-1, keepdim=True))[:, 0]
    scale = result.reshape(shape[:-1])
    return codes(y, scale), scale


BRIDGE = (  # path from MS-EDEN to Morse-4d, one change per rung: (rung, rule, rotation kind, MS-EDEN tensor step, change)
    ("ms_eden", ms_eden, "rht", True,
     "MS-EDEN: random-sign Hadamard, amax/6.07 microscale with a per-group correction, each microscale rounded "
     "stochastically"),
    ("one_constant", corrected_nearest, "rht", False,
     "one tensor-scale dither and one constant c instead of rounding each microscale stochastically"),
    ("haar", corrected_nearest, "haar64", False, "Haar rotation instead of the random-sign Hadamard"),
    ("best_of_4", offsets_rule(OFFSETS_4D), "haar64", False,
     "best of four microscales (steps -1, 0, +4, +5 from amax/6) instead of the corrected amax/6.07 (Morse-4d)"),
)
CHOICES = {  # other microscale choices in Morse's frame (Haar rotation, dither, constant)
    "stretch": stretch,          # amax/6.07 alone, no correction
    "morse_1d": one,             # nearest amax/6
    "morse_2d": two,             # best of amax/6 and amax/4
}
CLOSED = {
    "ls_extra": ls_extra,
    "refit": refit,
    "ls_exact_rounded": ls_exact_rounded,
    "ls_exact_unrounded": ls_exact_unrounded,
    "ls_exact_neighbor": ls_exact_neighbor,
    "ls_exact_e4m3": ls_exact_e4m3,
}


def decode(y, rule, tensor_step, generator):
    """Decode of y [tensors, groups, 16]; with tensor_step, MS-EDEN's stochastic E4M3 rounding at max / 256."""
    import torch
    q, scale = rule(y)
    if tensor_step:
        tensor = scale.amax(-1, keepdim=True) / MS_EDEN_TENSOR_MAX
        tensor = torch.where(tensor > 0, tensor, 1.)
        scale = stochastic_m3(scale / tensor, generator) * tensor
    return q * scale[..., None]


class _Sums:
    def __init__(self):
        self.xq = self.xx = self.qq = self.elements = 0.

    def add(self, x, decoded):
        x, decoded = x.double(), decoded.double()
        self.xq += float((x * decoded).sum())
        self.xx += float(x.square().sum())
        self.qq += float(decoded.square().sum())
        self.elements += x.numel()

    def result(self, constant=None):
        c = self.xq / self.xx if constant is None else constant
        unbiased = (self.qq / c ** 2 - 2 * self.xq / c + self.xx) / self.elements
        raw = (self.qq - 2 * self.xq + self.xx) / self.elements
        return {"constant": c, "mse_x1e3": unbiased * 1e3, "raw_mse_x1e3": raw * 1e3, "gain": self.xq / self.xx}


def gaussian(rules, generator, *, groups=1 << 21, tensor_groups=1 << 16, device="cpu"):
    """Per-element MSE x1e3 after dividing by each rule's measured constant, on N(0, 1) groups."""
    import torch
    sums = {name: _Sums() for name in rules}
    for _ in range(max(1, groups // tensor_groups)):
        x = torch.randn((1, tensor_groups, GROUP), generator=generator, device=device)
        rows = x.reshape(-1, min(512, tensor_groups), GROUP)
        u = torch.rand((rows.shape[0], 1, 1), generator=generator, device=device)
        for name, (rule, tensor_step) in rules.items():
            if tensor_step:
                decoded = decode(x, rule, True, generator)
            else:
                decoded = (decode(rows * torch.exp2(-u), rule, False, generator) * torch.exp2(u)).reshape(x.shape)
            sums[name].add(x, decoded)
    return {name: entry.result() for name, entry in sums.items()}


def offset_errors(generator, *, groups=1 << 18, offsets=EXHAUSTIVE, device="cpu"):
    """Per-group squared error, inner product and decode energy for every single E4M3 step from amax/6."""
    import torch
    x = torch.randn((groups // 64, 64, GROUP), generator=generator, device=device)
    u = torch.rand((groups // 64, 1, 1), generator=generator, device=device)
    y = x * torch.exp2(-u)
    sixth = _sixth(y)
    error, xq, qq = [], [], []
    for offset in offsets:
        scale = steps(sixth, offset)
        decoded = codes(y, scale) * scale[..., None] * torch.exp2(u)
        error.append((decoded - x).double().square().sum(-1).flatten())
        xq.append((decoded * x).double().sum(-1).flatten())
        qq.append(decoded.double().square().sum(-1).flatten())
    return torch.stack(error), torch.stack(xq), torch.stack(qq), x.double().square().sum()


def _set_mse(error, xq, qq, xx, rows):
    """Unbiased per-element MSE x1e3 of the lowest-error choice among `rows` of the offset tables."""
    pick = error[list(rows)].argmin(0, keepdim=True)
    sums = [float(table[list(rows)].gather(0, pick).sum()) for table in (xq, qq)]
    c = sums[0] / float(xx)
    elements = error.shape[1] * GROUP
    return (sums[1] / c ** 2 - 2 * sums[0] / c + float(xx)) / elements * 1e3, c


def best_sets(generator, *, groups=1 << 18, device="cpu", sizes=(1, 2, 3, 4, 5, 6, 7, 8)):
    """For each n, the n-step set from WINDOW with the lowest unbiased MSE; plus exhaustive coverage stats."""
    error, xq, qq, xx = offset_errors(generator, groups=groups, device=device)
    index = {offset: EXHAUSTIVE.index(offset) for offset in EXHAUSTIVE}
    winner = error.argmin(0)
    counts = {offset: int((winner == index[offset]).sum()) for offset in EXHAUSTIVE}
    result = {"groups": error.shape[1], "window": list(WINDOW), "histogram_of_exhaustive_winner": counts, "sets": {}}
    for n in sizes:
        scored = []
        for subset in itertools.combinations(WINDOW, n):
            mse, c = _set_mse(error, xq, qq, xx, [index[o] for o in subset])
            scored.append((mse, subset, c))
        scored.sort()
        mse, subset, c = scored[0]
        covered = sum(counts[o] for o in subset) / error.shape[1]
        result["sets"][str(n)] = {
            "offsets": list(subset),
            "mse_x1e3": mse,
            "constant": c,
            "share_of_groups_whose_exhaustive_winner_is_in_the_set": covered,
            "runner_up": {"offsets": list(scored[1][1]), "mse_x1e3": scored[1][0]} if len(scored) > 1 else None,
        }
    for name, offsets in (
        ("morse_4d", OFFSETS_4D),
        ("scalesearch_-2_6", tuple(range(-2, 7))),
        ("window", WINDOW),
        ("exhaustive", EXHAUSTIVE),
    ):
        mse, c = _set_mse(error, xq, qq, xx, [index[o] for o in offsets])
        result[name] = {
            "offsets": list(offsets),
            "mse_x1e3": mse,
            "constant": c,
            "share_of_groups_whose_exhaustive_winner_is_in_the_set": sum(counts[o] for o in offsets) / error.shape[1],
        }
    return result


def battery_inputs(generator, device="cpu"):
    """Five unit-norm BF16 blocks: Gaussian, Student-t3, one 40-sigma entry, 4-sparse, one-hot."""
    import torch
    normal = lambda *shape: torch.randn(shape, generator=generator, device=device)
    t3 = normal(128) / (normal(3, 128).square().sum(0) / 3).sqrt()
    spike = normal(128)
    spike[17] = 40.
    sparse = torch.zeros(128, device=device)
    sparse[torch.randperm(128, generator=generator, device=device)[:4]] = normal(4)
    onehot = torch.zeros(128, device=device)
    onehot[5] = 1.
    inputs = {"gaussian": normal(128), "student_t3": t3, "spike_40sigma": spike, "sparse4": sparse, "onehot": onehot}
    return {name: (value / value.norm()).bfloat16().float() for name, value in inputs.items()}


def _sylvester(device):
    import torch
    return torch.tensor(
        [[-1. if bin(i & j).count("1") % 2 else 1. for j in range(128)] for i in range(128)],
        device=device,
    ) / math.sqrt(128)


def battery(rules, constants, generator, *, draws=1 << 16, chunk=4096, device="cpu"):
    """Mean un-rotated decode of each structured block over fresh rotations and dithers, after 1/c."""
    import torch
    from .. import morse
    from .morse_check import _Moments
    inputs = battery_inputs(generator, device)
    sylvester = _sylvester(device)
    moments = {name: {block: _Moments(x) for block, x in inputs.items()} for name in rules}
    for _ in range(max(1, draws // chunk)):
        n = min(chunk, draws)
        haar = morse.rotations(n, device, generator, 64)
        signs = torch.randint(0, 2, (n, 128), generator=generator, device=device).float() * 2 - 1
        for block, x in inputs.items():
            u = torch.rand((n, 1, 1), generator=generator, device=device)
            frames = {
                "haar64": (torch.einsum("i,nij->nj", x, haar), lambda d: torch.einsum("nj,nij->ni", d, haar)),
                "rht": ((x * signs) @ sylvester, lambda d: (d @ sylvester) * signs),
            }
            for name, (rule, kind, tensor_step) in rules.items():
                rotated, back = frames[kind]
                shift = torch.zeros_like(u) if tensor_step else u
                y = rotated.reshape(n, 8, GROUP) * torch.exp2(-shift)
                decoded = (decode(y, rule, tensor_step, generator) * torch.exp2(shift)).reshape(n, 128)
                moments[name][block].add(back(decoded / constants[name]))
    return {name: {block: entry.result() for block, entry in values.items()} for name, values in moments.items()}


def rotation_search(generator, *, counts=(1, 2, 4, 8), blocks=1 << 15, draws=1 << 15, device="cpu"):
    """Best of K Haar(64) x 2 rotations per 128-block for Morse-4d, chosen by the block's own squared error."""
    import torch
    from .. import morse
    from .morse_check import _Moments
    rule = offsets_rule(OFFSETS_4D)

    def encode(x, k):
        n = x.shape[0]
        haar = morse.rotations(n * k, device, generator, 64).reshape(n, k, 128, 128)
        u = torch.rand((n, k, 1, 1), generator=generator, device=device)
        rotated = torch.einsum("ni,nkij->nkj", x, haar).reshape(n, k, 8, GROUP) * torch.exp2(-u)
        q, scale = rule(rotated)
        decoded = (q * scale[..., None] * torch.exp2(u)).reshape(n, k, 128)
        error = (decoded - rotated.reshape(n, k, 128) * torch.exp2(u)[..., 0]).square().sum(-1)
        pick = error.argmin(1)
        chosen = decoded[torch.arange(n, device=x.device), pick]
        return torch.einsum("nj,nij->ni", chosen, haar[torch.arange(n, device=x.device), pick])

    result = {}
    inputs = battery_inputs(generator, device)
    for k in counts:
        chunk = max(1, min(blocks, 4096 // k))
        sums = _Sums()
        for _ in range(max(1, blocks // chunk)):
            x = torch.randn((chunk, 128), generator=generator, device=device)
            sums.add(x, encode(x, k))
        gaussian_result = sums.result()
        moments = {block: _Moments(x) for block, x in inputs.items()}
        draw_chunk = max(1, min(draws, chunk))
        for _ in range(max(1, draws // draw_chunk)):
            for block, x in inputs.items():
                moments[block].add(encode(x.expand(draw_chunk, -1), k) / gaussian_result["constant"])
        result[str(k)] = {
            "gaussian": gaussian_result,
            "battery": {b: m.result() for b, m in moments.items()},
            "encodes_per_block": k,
        }
    return result


def _decoded_payload(rotated, rule, tensor_step, constant, generator):
    """One tensor (rotated FP32 matrix) through a rule with one dither, decoded and divided by c."""
    import torch
    from .morse_ablation_check import _Decoded
    rows, cols = rotated.shape
    u = 0. if tensor_step else float(torch.rand((), generator=generator, device=generator.device))
    y = rotated.reshape(1, rows * cols // GROUP, GROUP) * 2.0 ** -u
    decoded = decode(y, rule, tensor_step, generator).reshape(rows, cols) * (2.0 ** u / constant)
    return _Decoded(lambda: decoded)


def gemm_arms(backend, rules, constants, generator):
    """run_case arms (rotation kind, gradient encoder, saved-operand requantizer) for torch rules."""
    from .. import morse

    def arm(name, rule, kind, tensor_step):
        def gradient(dy, rotation, transpose):
            matrix, _ = backend._matrix(dy)
            return _decoded_payload(
                morse.rotate(matrix.T if transpose else matrix, rotation.h), rule, tensor_step,
                constants[name], generator,
            )

        def requantize(saved, rotation):
            return _decoded_payload(
                morse.rotate(saved_forward_bf16(saved).T, rotation.h), rule, tensor_step,
                constants[name], generator,
            )
        return kind, gradient, requantize

    return {name: arm(name, rule, kind, tensor_step) for name, (rule, kind, tensor_step) in rules.items()}


def named_rules(sets):
    """Every rule of the bridge, sweep and closed parts: name -> (rule, rotation kind, MS-EDEN tensor step)."""
    rules = {f"bridge_{name}": (rule, kind, step) for name, rule, kind, step, _ in BRIDGE}
    rules.update({f"choice_{name}": (rule, "haar64", False) for name, rule in CHOICES.items()})
    rules.update({f"sweep_{n}": (offsets_rule(tuple(entry["offsets"])), "haar64", False) for n, entry in sets.items()})
    rules.update({f"closed_{name}": (rule, "haar64", False) for name, rule in CLOSED.items()})
    return rules


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--parts", default="sets,gaussian,battery,rotations")
    parser.add_argument("--groups", type=int, default=1 << 21)
    parser.add_argument("--set-groups", type=int, default=1 << 18)
    parser.add_argument("--battery-draws", type=int, default=1 << 16)
    parser.add_argument("--rotation-blocks", type=int, default=1 << 15)
    parser.add_argument("--sets", type=Path, help="best sets (summary.json of an earlier run) instead of searching")
    parser.add_argument("--capture-manifest", type=Path, action="append", default=[])
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--gemm-rules", default="", help="comma-separated rule names for the GEMM part (default all)")
    args = parser.parse_args(argv)
    import torch
    torch.manual_seed(2027)
    args.output.mkdir(parents=True, exist_ok=False)
    parts = {part.strip() for part in args.parts.split(",") if part.strip()}
    summary = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "bridge": [{"rung": name, "rotation": kind, "change": change} for name, _, kind, _, change in BRIDGE],
        "complete": False,
    }
    started = time.time()

    def save():
        summary["elapsed_seconds"] = time.time() - started
        atomic_json(args.output / "summary.json", summary)

    generator = lambda seed: torch.Generator(device=args.device).manual_seed(seed)
    if args.sets is not None:
        summary["sets"] = json.loads(args.sets.read_text())["sets"]
    if "sets" in parts:
        summary["sets"] = best_sets(generator(2040), groups=args.set_groups, device=args.device)
        save()
        print(json.dumps({n: [e["offsets"], round(e["mse_x1e3"], 4)] for n, e in summary["sets"]["sets"].items()}), flush=True)

    needs_rules = bool({"gaussian", "battery"} & parts) or bool(args.capture_manifest)
    rules = None
    if needs_rules:
        if "sets" not in summary:
            raise ValueError("parts requiring rules need 'sets' in --parts or an existing --sets summary.json")
        rules = named_rules(summary["sets"]["sets"])
        rules["sweep_exhaustive"] = (offsets_rule(EXHAUSTIVE), "haar64", False)

    if "gaussian" in parts:
        summary["gaussian"] = gaussian(
            {name: (rule, step) for name, (rule, _, step) in rules.items()},
            generator(2041), groups=args.groups, device=args.device,
        )
        save()
        print(json.dumps({name: round(v["mse_x1e3"], 4) for name, v in summary["gaussian"].items()}), flush=True)

    constants = (
        {name: (1. if step else summary["gaussian"][name]["constant"]) for name, (_, _, step) in rules.items()}
        if rules is not None and "gaussian" in summary else None
    )
    if "battery" in parts:
        if constants is None:
            raise ValueError("'battery' requires 'gaussian' in --parts to supply calibrated constants")
        bridge = {name: rules[name] for name in rules if name.startswith("bridge_")}
        summary["battery"] = battery(bridge, constants, generator(2042), draws=args.battery_draws, device=args.device)
        save()
    if "rotations" in parts:
        summary["rotations"] = rotation_search(
            generator(2043), blocks=args.rotation_blocks, draws=args.battery_draws // 4, device=args.device
        )
        save()
    if args.capture_manifest:
        if constants is None:
            raise ValueError("--capture-manifest requires 'gaussian' in --parts to supply calibrated constants")
        from ..quartet2_native import NativePayload, Quartet2NativeBackend
        from . import morse_check
        from .morse_ablation_check import patched_eval_hooks
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
            raise RuntimeError("the GEMM part requires a Blackwell (SM 10.0) CUDA GPU")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        backend = Quartet2NativeBackend(torch.device("cuda", 0), mode="optimized")
        with patched_eval_hooks(patch_rotations=False):
            chosen = [name for name in args.gemm_rules.split(",") if name] or list(rules)
            arms = {"ms_eden": morse_check._arms(backend)["ms_eden"]}
            arms.update(gemm_arms(
                backend, {name: rules[name] for name in chosen}, constants,
                torch.Generator(device="cuda").manual_seed(2044),
            ))
            pool64 = morse_check._HaarPool(torch.Generator(device="cuda").manual_seed(2032), block=64)
            summary["gemms"], summary["manifests"] = [], {}
            summary["build"] = {key: value for key, value in backend.build_info().items() if key != "build_ninja"}
            for path in args.capture_manifest:
                path, manifest = load_manifest(path)
                summary["manifests"][str(path)] = file_sha256(path)
                for receipt in manifest["captures"]:
                    capture = path.parent / receipt["file"]
                    if file_sha256(capture) != receipt["sha256"]:
                        raise ValueError("capture bytes differ from manifest")
                    record = torch.load(capture, map_location="cuda:0", weights_only=True)
                    for phase, role in (("dgrad", "weight"), ("wgrad", "input")):
                        result = morse_check.run_case(
                            backend, arms, None, record["grad_output"],
                            NativePayload(**record[role]), phase, args.draws,
                            operand_draws=1, pool64=pool64,
                        )
                        summary["gemms"].append({
                            "name": f"{manifest['anchor']}/{record['module']}",
                            "phase": phase,
                            "arms": {
                                arm: {
                                    key: value[key]
                                    for key in ("single_draw_relative_mse", "single_draw_relative_mse_se",
                                                "gain_of_mean", "encode_seconds_median_after_first")
                                }
                                for arm, value in result["arms"].items()
                            },
                        })
                        save()
                        gc.collect()
                        torch.cuda.empty_cache()
                    del record
            summary["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    summary["complete"] = True
    save()


if __name__ == "__main__":
    main()
