"""Why rounding the continuous least-squares microscale can miss the best E4M3 value.

Computes the exact piecewise-quadratic squared error of a Gaussian 16-group as a function of its microscale: each fixed
code vector defines a convex parabola, and nearest-code rounding follows their non-convex lower envelope.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..evidence import atomic_json

CODES = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
MID = (CODES[1:] + CODES[:-1]) / 2
DEFAULT_GROUP = 15801


def codes(a, s):
    return CODES[np.searchsorted(MID, a / s, side="left")]


def error(a, s):
    return float(((a - s * codes(a, s)) ** 2).sum())


def optimum(a):
    bounds = np.sort((a[:, None] / MID).ravel())
    trial = np.concatenate((bounds[:1] * .5, (bounds[1:] + bounds[:-1]) * .5))
    states = [codes(a, t) for t in trial]
    q = max(states, key=lambda q: (a @ q) ** 2 / (q @ q))
    return float(a @ q / (q @ q)), states


def e4m3_grid(lo, hi):
    return np.array([v for e in range(-12, 8) for v in (2.0 ** e * (1 + m / 8) for m in range(8)) if lo <= v <= hi])


def analyze_group(group_index=DEFAULT_GROUP, *, seed=0, pool_size=1 << 16, lo=0.29, hi=0.66, samples=2000):
    a = np.abs(np.random.default_rng(seed).standard_normal((pool_size, 16)))[group_index]
    best_s, states = optimum(a)
    grid = e4m3_grid(lo, hi)
    below = float(grid[grid <= best_s][-1])
    above = float(grid[grid > best_s][0])
    winner = float(min(grid, key=lambda s: error(a, s)))
    xs = np.linspace(lo, hi, samples)
    ys = np.array([error(a, s) for s in xs])
    return {
        "group_index": group_index,
        "amax": float(a.max()),
        "amax_over_6": float(a.max() / 6),
        "amax_over_4": float(a.max() / 4),
        "continuous_optimum": {"scale": best_s, "error": error(a, best_s)},
        "neighbor_below": {"scale": below, "error": error(a, below)},
        "neighbor_above": {"scale": above, "error": error(a, above)},
        "best_e4m3": {"scale": winner, "error": error(a, winner)},
        "better_neighbor_over_best_e4m3": min(error(a, below), error(a, above)) / error(a, winner),
        "e4m3_grid": [{"scale": float(s), "error": error(a, s)} for s in grid],
        "curve_range": [lo, hi],
        "_arrays": {"a": a, "states": states, "xs": xs, "ys": ys, "grid": grid},
    }


def plot_group(analysis, path):
    import matplotlib.pyplot as plt

    a = analysis["_arrays"]["a"]
    states = analysis["_arrays"]["states"]
    xs = analysis["_arrays"]["xs"]
    ys = analysis["_arrays"]["ys"]
    grid = analysis["_arrays"]["grid"]
    lo, hi = analysis["curve_range"]
    best_s = analysis["continuous_optimum"]["scale"]
    below = analysis["neighbor_below"]["scale"]
    above = analysis["neighbor_above"]["scale"]
    winner = analysis["best_e4m3"]["scale"]

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    seen = set()
    for q in states:
        key = q.tobytes()
        if key in seen:
            continue
        seen.add(key)
        ax.plot(xs, ((a - xs[:, None] * q) ** 2).sum(1), color="#d0d0d0", linewidth=0.5, zorder=1)
    ax.plot(xs, ys, color="#111111", linewidth=1.3, zorder=3, label="Lower envelope")
    ax.plot(grid, [error(a, s) for s in grid], "o", color="#777777", markersize=3.5, zorder=4, label="E4M3 grid")
    ax.plot([below, above], [error(a, below), error(a, above)], "o", color="#d95f02", markersize=5.0, zorder=5,
            label="E4M3 neighbors of optimum")
    ax.plot([winner], [error(a, winner)], "o", color="#1b9e77", markersize=5.5, zorder=6, label="Best E4M3 scale")
    ax.plot([best_s], [error(a, best_s)], "D", color="#111111", markersize=4.5, zorder=6, label="Continuous optimum")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Microscale")
    ax.set_ylabel("Squared error of the group")
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--plot", type=Path, help="Optional matplotlib figure path (.png or .pdf)")
    parser.add_argument("--group", type=int, default=DEFAULT_GROUP)
    args = parser.parse_args(argv)
    analysis = analyze_group(group_index=args.group)
    if args.plot is not None:
        plot_group(analysis, args.plot)
    summary = {k: v for k, v in analysis.items() if k != "_arrays"}
    if args.output is not None:
        atomic_json(args.output, summary)
    print(json.dumps({
        "continuous_optimum": summary["continuous_optimum"],
        "neighbor_below": summary["neighbor_below"],
        "neighbor_above": summary["neighbor_above"],
        "best_e4m3": summary["best_e4m3"],
        "better_neighbor_over_best_e4m3": summary["better_neighbor_over_best_e4m3"],
    }, indent=2))


if __name__ == "__main__":
    main()
