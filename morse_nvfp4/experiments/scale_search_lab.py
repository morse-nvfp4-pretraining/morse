"""Scale-search thread layouts and least-squares microscales: compiles csrc/scale_search_lab/lab.cu with nvcc,
records registers, spills and SASS opcode counts per kernel instantiation, and benchmarks/checks them on a GPU.

Usage:
  python -m morse_nvfp4.experiments.scale_search_lab --output DIR [--nvcc PATH]
      [--shapes 32768x8192,8192x8192] [--compile-only] [--check 2048x8192]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parents[1] / "csrc" / "scale_search_lab" / "lab.cu"
FLAGS = ("-O3", "-std=c++17", "-arch=sm_100a", "-lineinfo")
LAYOUTS = ("thread_per_group", "lanes2", "lanes4", "lanes16", "lane_per_candidate")
LEAST_SQUARES = ("ls_refit", "ls_extra", "ls_exact_full", "ls_exact", "ls_neighbor", "ls_e4m3", "ls_exact_steps")
OPCODES = {
    "SHFL": ("SHFL",), "FFMA": ("FFMA",), "FFMA2": ("FFMA2",), "FMUL": ("FMUL",), "FMUL2": ("FMUL2",),
    "FADD": ("FADD",), "FADD2": ("FADD2",), "FMNMX": ("FMNMX", "FMNMX3"), "F2FP": ("F2FP",),
    "HADD2": ("HADD2",), "I2F": ("I2F", "I2FP"), "F2I": ("F2I", "F2IP"), "LDG": ("LDG",), "STG": ("STG",),
    "BRA": ("BRA",), "LDS": ("LDS",), "STS": ("STS",), "MUFU": ("MUFU",), "POPC": ("POPC",),
}


def run(command, **kwargs):
    return subprocess.run([str(part) for part in command], check=True, capture_output=True, text=True, **kwargs)


def kernel(symbol):
    """(layout or function name, n or None) of a mangled kernel symbol."""
    for name in LAYOUTS:
        match = re.search(rf"{len(name)}{name}ILi(\d+)E", symbol)
        if match:
            return name, int(match.group(1))
    match = re.match(r"_Z(\d+)", symbol)
    return (symbol[match.end():match.end() + int(match.group(1))] if match else symbol), None


def resources(text):
    """Registers, stack and spill bytes per function from ptxas -v."""
    result, current = {}, None
    for line in text.splitlines():
        if match := re.search(r"Compiling entry function '([^']+)'", line) or re.search(r"Function properties for (\S+)", line):
            current = result.setdefault(match.group(1), {})
        elif current is not None and (match := re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)):
            current.update(stack=int(match.group(1)), spill_stores=int(match.group(2)), spill_loads=int(match.group(3)))
        elif current is not None and (match := re.search(r"Used (\d+) registers", line)):
            current["registers"] = int(match.group(1))
    return result


def sass(text):
    """Opcode histogram per function from cuobjdump -sass (predicates and modifiers stripped)."""
    result, current = {}, None
    for line in text.splitlines():
        if match := re.match(r"\s*Function : (\S+)", line):
            current = result.setdefault(match.group(1), {})
        elif current is not None and (match := re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\w*\s+)?([A-Z][A-Z0-9_]*)", line)):
            current[match.group(1)] = current.get(match.group(1), 0) + 1
    return result


def gpu_visible():
    tool = shutil.which("nvidia-smi")
    if not tool:
        return False
    listing = subprocess.run([tool, "-L"], capture_output=True, text=True)
    return listing.returncode == 0 and "GPU" in listing.stdout


def compile_lab(out, nvcc):
    cuobjdump_candidate = nvcc.with_name("cuobjdump")
    if cuobjdump_candidate.exists():
        cuobjdump = cuobjdump_candidate
    else:
        found = shutil.which("cuobjdump")
        if found is None:
            raise FileNotFoundError("cuobjdump not found next to nvcc or on PATH")
        cuobjdump = Path(found)
    run([nvcc, *FLAGS, "-o", out / "lab", SOURCE])
    verbose = run([nvcc, *FLAGS, "-cubin", "-Xptxas", "-v", "-o", out / "lab.cubin", SOURCE])
    listing = run([cuobjdump, "-sass", out / "lab.cubin"]).stdout
    (out / "lab.sass").write_text(listing)
    usage, histograms = resources(verbose.stderr + verbose.stdout), sass(listing)
    order = {name: i for i, name in enumerate(LAYOUTS + LEAST_SQUARES)}
    kernels = []
    for symbol, histogram in histograms.items():
        layout, n = kernel(symbol)
        kernels.append({
            "symbol": symbol,
            "layout": layout,
            "n": n,
            **usage.get(symbol, {}),
            "sass": {family: sum(histogram.get(op, 0) for op in ops) for family, ops in OPCODES.items()},
            "instructions": sum(count for op, count in histogram.items() if op != "NOP"),
            "histogram": dict(sorted(histogram.items())),
        })
    kernels.sort(key=lambda k: (order.get(k["layout"], len(order)), k["layout"], k["n"] or 0))
    return {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "nvcc": run([nvcc, "--version"]).stdout.strip(),
        "flags": list(FLAGS),
        "binary_sha256": hashlib.sha256((out / "lab").read_bytes()).hexdigest(),
        "cubin_sha256": hashlib.sha256((out / "lab.cubin").read_bytes()).hexdigest(),
        "ptxas": verbose.stderr,
        "kernels": kernels,
    }


def table(kernels):
    columns = ("SHFL", "FFMA", "FMUL", "FADD", "FMNMX", "F2FP", "HADD2", "LDG", "STG", "BRA", "LDS")
    lines = [f"{'layout':<20}{'n':>3}{'regs':>6}{'spill':>7}" + "".join(f"{c:>7}" for c in columns) + f"{'instr':>8}"]
    for k in kernels:
        if k["n"] is None and k["layout"] not in ("copy", *LEAST_SQUARES):
            continue
        spill = k.get("spill_stores", 0) + k.get("spill_loads", 0)
        lines.append(
            f"{k['layout']:<20}{k['n'] or '-':>3}{k.get('registers', '?'):>6}{spill:>7}"
            + "".join(f"{k['sass'][c]:>7}" for c in columns)
            + f"{k['instructions']:>8}"
        )
    return "\n".join(lines)


def check(out, shape):
    """Compare every kernel of one lab --dump launch against its torch reference rule."""
    rows, cols = shape.lower().split("x")
    directory = out / "check"
    directory.mkdir(exist_ok=True)
    info = json.loads(run([out / "lab", "--M", rows, "--K", cols, "--dump", directory]).stdout.strip().splitlines()[-1])
    return {"shape": shape, **compare(directory, info)}


def compare(directory, info):
    """Compare dumped CUDA codes and microscales per kernel and group against morse_bridge reference rules."""
    import torch
    from ..quartet2_backward import _values
    from . import morse_bridge as mb

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def read(name, dtype):
        return torch.frombuffer(bytearray((directory / name).read_bytes()), dtype=dtype).to(device)

    y = read("x.bin", torch.bfloat16).float().reshape(-1, 16) / info["g"]
    y64 = y.double()
    rules = {
        "morse_1d": ("offsets_rule((0,))", mb.offsets_rule((0,))),
        "morse_4d": ("offsets_rule(OFFSETS_4D)", mb.offsets_rule(mb.OFFSETS_4D)),
        "ls_refit": ("refit", mb.refit),
        "ls_extra": ("ls_extra", mb.ls_extra),
        "ls_exact_full": ("ls_exact_rounded", mb.ls_exact_rounded),
        "ls_exact": ("ls_exact_rounded", mb.ls_exact_rounded),
        "ls_neighbor": ("ls_exact_neighbor", mb.ls_exact_neighbor),
        "ls_e4m3": ("ls_exact_e4m3", mb.ls_exact_e4m3),
        "ls_exact_steps": ("ls_exact_rounded", mb.ls_exact_rounded),
    }
    references, kernels = {}, {}
    for name in info["kernels"]:
        label, rule = rules[name]
        if label not in references:
            q, scale = rule(y)
            q, scale = q.double(), scale.double()
            references[label] = (q, scale, (y64 - q * scale[:, None]).square().sum(-1))
        q_ref, s_ref, e_ref = references[label]
        packed = read(name + ".codes", torch.uint8)
        q = _values(torch.stack((packed & 15, packed >> 4), -1).reshape(-1, 16)).double()
        scale = read(name + ".scales", torch.uint8).view(torch.float8_e4m3fn).float().double()
        error = (y64 - q * scale[:, None]).square().sum(-1)
        same = (scale == s_ref) & (q == q_ref).all(-1)
        tie = ~same & (error == e_ref)
        other = ~same & ~tie
        relative = ((error - e_ref) / e_ref)[other]
        kernels[name] = {
            "reference": f"morse_bridge.{label}",
            "identical_groups": int(same.sum()),
            "different_scale_groups": int((scale != s_ref).sum()),
            "same_error_differences": int(tie.sum()),
            "other_differences": int(other.sum()),
            "other_lower_error": int((relative < 0).sum()),
            "other_higher_error": int((relative > 0).sum()),
            "other_max_abs_relative_error_difference": float(relative.abs().max()) if other.any() else 0.,
            "total_error_ratio_minus_1": float(error.sum() / e_ref.sum() - 1),
            "examples": [
                {
                    "group": int(i),
                    "scale": float(scale[i]),
                    "reference_scale": float(s_ref[i]),
                    "error": float(error[i]),
                    "reference_error": float(e_ref[i]),
                }
                for i in other.nonzero()[:4, 0].tolist()
            ],
        }
    raw = {
        name: (directory / f"{name}.codes").read_bytes() + (directory / f"{name}.scales").read_bytes()
        for name in ("ls_exact_full", "ls_exact", "ls_exact_steps")
    }
    steps = read("steps.bin", torch.uint8).float()
    return {
        "groups": y.shape[0],
        "g": info["g"],
        "kernels": kernels,
        "ls_exact_bytes_equal_ls_exact_full": raw["ls_exact"] == raw["ls_exact_full"],
        "ls_exact_steps_bytes_equal_ls_exact": raw["ls_exact_steps"] == raw["ls_exact"],
        "bracketed_steps": {
            "mean": float(steps.mean()),
            "p50": float(steps.quantile(.5)),
            "p90": float(steps.quantile(.9)),
            "max": float(steps.max()),
            "warp_max_mean": float(steps.reshape(-1, 32).amax(1).mean()),
            "full_sweep": 112,
        },
    }


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--nvcc", type=Path)
    result.add_argument("--shapes", default="32768x8192,8192x8192")
    result.add_argument("--compile-only", action="store_true")
    result.add_argument("--iters", type=int, default=100)
    result.add_argument("--warmup", type=int, default=10)
    result.add_argument("--offsets", action="append", default=[], help="n:o1,...,on (repeatable), passed to the binary")
    result.add_argument("--check", metavar="MxK", help="compare each least-squares kernel with its torch rule")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    nvcc = (args.nvcc or Path(shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")).expanduser()
    record = compile_lab(out, nvcc)
    record["runs"] = []
    path = out / "lab.json"
    path.write_text(json.dumps(record, indent=1))
    print(table(record["kernels"]), flush=True)
    if args.compile_only or not gpu_visible():
        record["gpu"] = "skipped (--compile-only)" if args.compile_only else "no GPU visible"
    else:
        extra = [option for offsets in args.offsets for option in ("--offsets", offsets)]
        for shape in args.shapes.split(","):
            rows, cols = shape.lower().split("x")
            lines = run([out / "lab", "--M", rows, "--K", cols, "--iters", args.iters, "--warmup", args.warmup, *extra]).stdout
            results = [json.loads(line) for line in lines.splitlines() if line.strip()]
            record["runs"].append({"shape": shape, "results": results[:-1], "device": results[-1]})
            path.write_text(json.dumps(record, indent=1))
            for r in results[:-1]:
                against = next((key[len("code_byte_mismatches_vs_"):] for key in r if key.startswith("code_byte_mismatches_vs_")), None)
                compared = (
                    f"  mismatches vs {against} {r['code_byte_mismatches_vs_' + against]}/"
                    f"{r['scale_byte_mismatches_vs_' + against]}"
                    if against else ""
                )
                print(
                    f"{shape} {r['layout']:<20}{r['n']:>3}{r['median_ms']:>11.4f} ms{r['effective_GBps']:>10.1f} GB/s"
                    + compared,
                    flush=True,
                )
            print(json.dumps(results[-1]), flush=True)
        if args.check:
            record["check"] = check(out, args.check)
            path.write_text(json.dumps(record, indent=1))
            for name, k in record["check"]["kernels"].items():
                print(
                    f"check {name:<16} identical {k['identical_groups']}/{record['check']['groups']}  same-error "
                    f"{k['same_error_differences']}  other {k['other_differences']} "
                    f"(max rel {k['other_max_abs_relative_error_difference']:.2e})"
                    f"  total error {k['total_error_ratio_minus_1']:+.2e}",
                    flush=True,
                )
            print(json.dumps({key: value for key, value in record["check"].items() if key != "kernels"}), flush=True)
    path.write_text(json.dumps(record, indent=1))
    print(json.dumps({"output": str(path), "gpu": record.get("gpu", "ran")}))


if __name__ == "__main__":
    main()
