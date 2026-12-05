"""Morse encoder checks on a Blackwell GPU (torch reference): calibration, bias battery, real-tensor error.

Calibration measures c = E<y, Q(y)> / E||y||^2 on dithered N(0, 1) blocks (each
block its own tensor and dither). The bias battery averages un-rotated decodes
of five fixed unit-norm blocks over fresh rotations. Real-tensor cases reuse
captured operands: products are FP32 decodes of actual packed payloads against
FP32 BF16-dY x native BF16 decode of the saved forward operand. Arms that use
the native signed H128 share its draw; Haar arms share one Haar draw.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path

from ..evidence import atomic_json
from .common import (
    file_sha256,
    load_manifest,
    operand_error,
    rotation_matrix,
    saved_forward_bf16,
    sum2,
    sync,
    update_elements,
)


def calibrate(rule, blocks, generator, *, chunk=1 << 16, device="cuda"):
    """Constant c and per-element error (x1e3) of one rule, before and after dividing by c."""
    import torch
    from .. import morse
    sums, ratios, done = torch.zeros(4, dtype=torch.float64, device=device), [], 0
    while done < blocks:
        count = min(chunk, blocks - done)
        y = torch.randn((count, morse.BLOCK), generator=generator, device=device)
        q = morse.dequantize_rows(y, torch.rand(count, generator=generator, device=device), rule)
        part = torch.stack([
            (y * q).sum(dtype=torch.float64),
            (y * y).sum(dtype=torch.float64),
            (q * q).sum(dtype=torch.float64),
            (y - q).square().sum(dtype=torch.float64),
        ])
        sums += part
        ratios.append(part[0] / part[1])
        done += count
    yq, yy, qq, ee = sums.tolist()
    c, elements = yq / yy, blocks * morse.BLOCK
    ratios = torch.stack(ratios).tolist()
    se = statistics.stdev(ratios) / math.sqrt(len(ratios)) if len(ratios) > 1 else 0.
    return {
        "constant": c,
        "constant_se": se,
        "blocks": blocks,
        "mse_x1e3_before_division": ee / elements * 1e3,
        "mse_x1e3_unbiased": (yy - 2 * yq / c + qq / c ** 2) / elements * 1e3,
    }


def flatness(
    rule,
    constant,
    generator,
    *,
    blocks=1 << 20,
    factors=(1., 1.1, 1.3, 1.5, 1.7, 1.9, 1.3 * 2 ** -12, 1.7 * 2 ** 12),
    device="cuda",
):
    """c at rescaled inputs, with the dither and without it (U = 0), on the same Gaussian blocks."""
    import torch
    from .. import morse
    y = torch.randn((blocks, morse.BLOCK), generator=generator, device=device)
    dither = torch.rand(blocks, generator=generator, device=device)
    rows = []
    for factor in factors:
        scaled = y * factor
        energy = scaled.square().sum(dtype=torch.float64)
        row = {"factor": factor}
        for name, u in (("dithered", dither), ("undithered", torch.zeros_like(dither))):
            q = morse.dequantize_rows(scaled, u, rule)
            per_block = (scaled * q).sum(-1, dtype=torch.float64) / scaled.square().sum(-1, dtype=torch.float64)
            value = float((scaled * q).sum(dtype=torch.float64) / energy)
            row[name] = {
                "constant": value,
                "relative_to_calibrated": value / constant - 1,
                "se": float(per_block.std() / math.sqrt(blocks)),
            }
        rows.append(row)
    return rows


def battery_inputs(generator, device="cuda"):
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


class _Moments:
    """Along-x and orthogonal bias of a running mean of un-rotated decodes, noise-corrected."""

    def __init__(self, x):
        import torch
        self.x, self.n = x.double(), 0
        self.total = torch.zeros_like(self.x)
        self.square = self.along = self.along_square = 0.

    def add(self, decoded):
        decoded = decoded.double()
        unit = self.x / self.x.norm()
        along = decoded @ unit
        self.n += decoded.shape[0]
        self.total += decoded.sum(0)
        self.square += float(decoded.square().sum())
        self.along += float(along.sum())
        self.along_square += float(along.square().sum())

    def result(self):
        norm, unit, n = float(self.x.norm()), self.x / self.x.norm(), self.n
        mean = self.total / n
        mean_along = self.along / n
        variance_along = max(0., (self.along_square - n * mean_along ** 2) / (n - 1))
        trace = max(0., (self.square - n * float(mean.square().sum())) / (n - 1))
        perpendicular = mean - float(mean @ unit) * unit
        noise = max(0., (trace - variance_along) / n)
        squared = float(perpendicular.square().sum()) - noise
        return {
            "draws": n,
            "along_bias": mean_along / norm - 1,
            "along_se": math.sqrt(variance_along / n) / norm,
            "orthogonal_bias": math.sqrt(max(squared, 0.)) / norm,
            "orthogonal_noise_floor": math.sqrt(noise) / norm,
            "orthogonal_bias_squared_corrected": squared / norm ** 2,
        }


def battery(backend, constants, generator, *, draws=1 << 16, native_draws=1 << 14, chunk=4096):
    """Mean un-rotated decode over fresh rotations for each input and arm."""
    import torch
    from .. import morse
    from ..quartet2_native import decode
    inputs = battery_inputs(generator)
    haar_rules, rht_rules = ("1d", "2d", "4d"), ("2d", "4d")
    moments = {f"morse_{rule}_h128": {name: _Moments(x) for name, x in inputs.items()} for rule in haar_rules}
    moments.update({f"morse_{rule}_rht": {name: _Moments(x) for name, x in inputs.items()} for rule in rht_rules})
    moments["ms_eden_native"] = {name: _Moments(x) for name, x in inputs.items()}
    sylvester = torch.tensor(
        [[-1. if bin(i & j).count("1") % 2 else 1. for j in range(128)] for i in range(128)],
        device="cuda",
    ) / math.sqrt(128)
    for _ in range(draws // chunk):
        q = morse.haar(chunk, "cuda", generator)
        signs = torch.randint(0, 2, (chunk, 128), generator=generator, device="cuda").float() * 2 - 1
        for name, x in inputs.items():
            dither = torch.rand(chunk, generator=generator, device="cuda")
            rotated = torch.einsum("i,nij->nj", x, q)
            for rule in haar_rules:
                decoded = morse.dequantize_rows(rotated, dither, rule) / constants[rule]
                moments[f"morse_{rule}_h128"][name].add(torch.einsum("nj,nij->ni", decoded, q))
            rotated = (x * signs) @ sylvester
            for rule in rht_rules:
                decoded = morse.dequantize_rows(rotated, dither, rule) / constants[rule]
                moments[f"morse_{rule}_rht"][name].add((decoded @ sylvester) * signs)
    matrix = torch.zeros((128, 128), dtype=torch.bfloat16, device="cuda")
    names = list(inputs)
    for index, name in enumerate(names):
        matrix[index] = inputs[name].bfloat16()
    for _ in range(native_draws):
        rotation = backend.rotate()
        inverse = rotation_matrix(rotation.h) / float(128 * rotation.h.float()[0, 0] ** 2)
        decoded = decode(backend.quantize_gradient(matrix, rotation))[:len(names)] @ inverse
        for index, name in enumerate(names):
            moments["ms_eden_native"][name].add(decoded[index:index + 1])
    return {
        "inputs": {name: {"nonzeros": int((x != 0).sum()), "max_abs": float(x.abs().max())} for name, x in inputs.items()},
        "arms": {arm: {name: entry.result() for name, entry in values.items()} for arm, values in moments.items()},
    }


class _HaarPool:
    def __init__(self, generator, size=256, block=128):
        self.generator, self.size, self.block, self.items = generator, size, block, []

    def next(self):
        from .. import morse
        if not self.items:
            self.items = list(
                morse.rotations(self.size, self.generator.device, self.generator, self.block)
                .bfloat16().unbind(0)
            )
        return self.items.pop()


def _arms(backend, implementation="torch"):
    from .. import morse

    def morse_arm(rule, kind):
        return (
            kind,
            lambda dy, rotation, transpose: morse.quantize_gradient(
                backend, dy, rotation, transpose=transpose, rule=rule, implementation=implementation),
            lambda saved, rotation: morse.requantize(
                backend, saved, rotation, rule=rule, implementation=implementation),
        )

    return {
        "ms_eden": (
            "native",
            lambda dy, rotation, transpose: backend.quantize_gradient(dy, rotation, transpose=transpose),
            lambda saved, rotation: backend.requantize(saved, rotation),
        ),
        "morse_2d_h128": morse_arm("2d", "haar"),
        "morse_4d_h128": morse_arm("4d", "haar"),
        "morse_2d_rht": morse_arm("2d", "rht"),
        "morse_2d": morse_arm("2d", "haar64"),
        "morse_4d": morse_arm("4d", "haar64"),
    }


def _rotations(backend, pool, pool64=None):
    """One native and one Haar draw; each kind's rotation object, stored-order transform and exact inverse."""
    import torch
    from ..quartet2_native import Rotation
    native = backend.rotate()
    matrix = rotation_matrix(native.h)
    native_transform = matrix.T.contiguous()
    native_inverse = matrix / float(128 * native.h.float()[0, 0] ** 2)
    result = {
        "native": (native, native_transform, native_inverse),
        "rht": (Rotation(native_transform), native_transform, native_inverse),
    }
    for kind, source in (("haar", pool), ("haar64", pool64)):
        if source is not None:
            haar = source.next()
            result[kind] = (Rotation(haar), haar.float(), torch.linalg.inv(haar.double()).float())
    return result


def run_case(backend, arms, pool, dy, saved, phase, draws, *, operand_draws=4, chains=4, pool64=None):
    """Product and operand error of each arm under shared fresh rotations."""
    import torch
    from .. import morse
    from ..quartet2_native import decode
    rows, cols = saved.original_shape
    saved_bf16 = saved_forward_bf16(saved)
    transpose = phase == "wgrad"
    reference = (dy.T if transpose else dy).float() @ saved_bf16[:rows, :cols].float()
    norm = sum2(reference)
    padded, _ = backend._matrix(dy)
    sources = (padded.T if transpose else padded, saved_bf16.T)
    originals = tuple(value.float() for value in sources)
    energies = tuple(sum2(value) for value in originals)
    marks = {2 ** k for k in range(int(math.log2(draws)) + 1)}
    state = {
        arm: {
            "mean": torch.zeros_like(reference),
            "chains": [torch.zeros_like(reference) for _ in range(chains)],
            "operand_means": [torch.zeros_like(value) for value in originals],
            "single": [],
            "gain": [],
            "curve": [],
            "operand_curve": [],
            "operands": [],
            "seconds": [],
        }
        for arm in arms
    }
    for draw in range(1, draws + 1):
        rotations = _rotations(backend, pool, pool64)
        for arm, (kind, gradient, requantize) in arms.items():
            rotation, transform, inverse = rotations[kind]
            sync()
            started = time.perf_counter()
            a, b = gradient(dy, rotation, transpose), requantize(saved, rotation)
            sync()
            entry = state[arm]
            entry["seconds"].append(time.perf_counter() - started)
            qa, qb = decode(a), decode(b)
            product = (qa @ qb.T)[:reference.shape[0], :reference.shape[1]]
            entry["mean"] += (product - entry["mean"]) / draw
            entry["chains"][(draw - 1) % chains] += product
            entry["single"].append(sum2(product - reference) / norm)
            entry["gain"].append(float(torch.sum(product.double() * reference.double())) / norm)
            for mean, quantized in zip(entry["operand_means"], (qa, qb)):
                mean += ((quantized.reshape(-1, 128) @ inverse).reshape(quantized.shape) - mean) / draw
            if draw in marks:
                entry["curve"].append({"draws": draw, "relative_mse_of_mean": sum2(entry["mean"] - reference) / norm})
                entry["operand_curve"].append({
                    "draws": draw,
                    **{
                        role: sum2(mean - original) / energy
                        for role, mean, original, energy in zip(("raw_dy", "saved"), entry["operand_means"], originals, energies)
                    },
                })
            if draw <= operand_draws:
                rotated = tuple(morse.rotate(value, transform) for value in sources)
                entry["operands"].append({"raw_dy": operand_error(qa, rotated[0]), "saved": operand_error(qb, rotated[1])})
                del rotated
            del a, b, qa, qb, product
    result = {
        "phase": phase,
        "draws": draws,
        "reference": "FP32 BF16-dY x native BF16 decode of saved forward",
        "dy_shape": list(dy.shape),
        "saved_shape": [rows, cols],
        "arms": {},
    }
    for arm, entry in state.items():
        single, final = statistics.mean(entry["single"]), entry["curve"][-1]["relative_mse_of_mean"]
        means = [chain / len(range(index, draws, chains)) for index, chain in enumerate(entry["chains"])]
        pairs = [
            float(torch.sum((means[i] - reference).double() * (means[j] - reference).double())) / norm
            for i in range(chains) for j in range(i + 1, chains)
        ]
        result["arms"][arm] = {
            "single_draw_relative_mse": single,
            "single_draw_relative_mse_se": statistics.stdev(entry["single"]) / math.sqrt(draws),
            "gain_of_mean": float(torch.sum(entry["mean"].double() * reference.double())) / norm,
            "gain_se": statistics.stdev(entry["gain"]) / math.sqrt(draws),
            "bias_squared_from_curve": (draws * final - single) / (draws - 1),
            "bias_squared_from_chains": statistics.mean(pairs),
            "bias_squared_from_chains_se": statistics.stdev(pairs) / math.sqrt(len(pairs)),
            "curve": entry["curve"],
            "operand_curve": entry["operand_curve"],
            "operands": {
                role: {key: statistics.mean(row[role][key] for row in entry["operands"])
                       for key in ("relative_mse", "inner_product_bias")}
                for role in ("raw_dy", "saved")
            },
            "encode_seconds_median_after_first": statistics.median(entry["seconds"][1:]),
            "encoded_elements": int(math.prod(padded.shape) + math.prod(saved.padded_shape)),
        }
        if arm != "ms_eden" and "ms_eden" in state:
            differences = [x - y for x, y in zip(entry["single"], state["ms_eden"]["single"])]
            result["arms"][arm]["paired_vs_ms_eden"] = {
                "single_draw_relative_mse_difference": statistics.mean(differences),
                "se": statistics.stdev(differences) / math.sqrt(draws),
                "ratio": single / statistics.mean(state["ms_eden"]["single"]),
            }
    return result


def gaussian_payloads(backend, arms, pool, *, draws=4, shape=(4096, 4096)):
    """Per-element rotated-frame error of each arm's actual payload on N(0, 1) data."""
    import torch
    from .. import morse
    from ..quartet2_native import decode
    generator = torch.Generator(device="cuda").manual_seed(2027)
    value = torch.randn(shape, generator=generator, device="cuda").bfloat16()
    rows = {arm: [] for arm in arms}
    for _ in range(draws):
        rotations = _rotations(backend, pool)
        for arm, (kind, gradient, _) in arms.items():
            rotation, transform, _ = rotations[kind]
            rotated = morse.rotate(value, transform)
            quantized = decode(gradient(value, rotation, False))
            rows[arm].append({
                "mse_x1e3": float((quantized - rotated).double().square().mean()) * 1e3,
                "inner_product_bias": float(
                    torch.sum(quantized.double() * rotated.double()) / torch.sum(rotated.double().square())
                ) - 1,
            })
    return {arm: {key: statistics.mean(row[key] for row in values) for key in values[0]} for arm, values in rows.items()}


def qr_seconds(repeats=20):
    from .. import morse
    result = {}
    for count in (1, 256):
        morse.haar(count, "cuda")
        sync()
        started = time.perf_counter()
        for _ in range(repeats):
            morse.haar(count, "cuda")
        sync()
        result[str(count)] = (time.perf_counter() - started) / repeats
    return result


def _cuda_seconds(function, repeats=20, warmup=3):
    import torch
    for _ in range(warmup):
        function()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        function()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / 1e3 / repeats


def compare(reference, fused, rotated):
    import torch
    from ..quartet2_native import decode
    expected, actual = decode(reference), decode(fused)
    energy = sum2(rotated)
    return {
        "tensor_scale_equal": bool(torch.equal(reference.tensor_scale, fused.tensor_scale)),
        "tensor_scales": [float(reference.tensor_scale), float(fused.tensor_scale)],
        "differing_code_bytes": int((reference.data != fused.data).sum()),
        "code_bytes": int(reference.data.numel()),
        "differing_scale_bytes": int((reference.scales.view(torch.uint8) != fused.scales.view(torch.uint8)).sum()),
        "scale_bytes": int(reference.scales.numel()),
        "relative_mse": {"torch": sum2(expected - rotated) / energy, "cuda": sum2(actual - rotated) / energy},
        "relative_decode_difference": sum2(expected - actual) / energy,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-manifest", type=Path, action="append", default=[])
    parser.add_argument("--calibration-blocks", type=int, default=10_000_000)
    parser.add_argument("--battery-draws", type=int, default=1 << 16)
    parser.add_argument("--native-battery-draws", type=int, default=1 << 14)
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--synthetic-draws", type=int, default=2048)
    args = parser.parse_args(argv)
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("Morse checks require a Blackwell (SM 10.0) CUDA GPU")
    from .. import morse
    from ..quartet2_native import NativePayload, Quartet2NativeBackend
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(2027)
    torch.cuda.manual_seed(2027)
    args.output.mkdir(parents=True, exist_ok=False)
    backend = Quartet2NativeBackend(torch.device("cuda", 0), mode="optimized")
    manifests = [load_manifest(path) for path in args.capture_manifest]
    summary = {
        "settings": {rule: morse.settings(rule, block=128) for rule in morse.RULES},
        "args": {k: str(v) for k, v in vars(args).items()},
        "build": {key: value for key, value in backend.build_info().items() if key != "build_ninja"},
        "manifests": {str(path): file_sha256(path) for path, _ in manifests},
        "update_elements_per_rank": update_elements(),
        "cases": [],
        "complete": False,
    }
    started = time.time()

    def save(name, record):
        atomic_json(args.output / name, record)
        summary["elapsed_seconds"] = time.time() - started
        summary["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        atomic_json(args.output / "summary.json", summary)
        gc.collect()
        torch.cuda.empty_cache()

    saved_constants = dict(morse.CONSTANTS)
    try:
        generator = torch.Generator(device="cuda").manual_seed(2030)
        summary["calibration"] = {rule: calibrate(rule, args.calibration_blocks, generator) for rule in morse.RULES}
        for rule in morse.RULES:
            morse.CONSTANTS[rule] = summary["calibration"][rule]["constant"]
        summary["constants_used"] = dict(morse.CONSTANTS)
        save("summary.json", summary)
        print(json.dumps(summary["calibration"], sort_keys=True), flush=True)
        summary["flatness"] = {rule: flatness(rule, morse.CONSTANTS[rule], generator) for rule in ("2d", "4d")}
        save("summary.json", summary)
        summary["qr_seconds"] = qr_seconds()
        record = battery(backend, morse.CONSTANTS, generator, draws=args.battery_draws,
                         native_draws=args.native_battery_draws)
        summary["battery"] = record
        save("battery.json", record)
        print(json.dumps({
            arm: {
                name: [round(v["along_bias"] * 100, 4), round(v["orthogonal_bias"] * 100, 4),
                       round(v["orthogonal_noise_floor"] * 100, 4)]
                for name, v in values.items()
            }
            for arm, values in record["arms"].items()
        }, sort_keys=True), flush=True)
        arms = {
            name: arm
            for name, arm in _arms(backend).items()
            if name in ("ms_eden", "morse_2d_h128", "morse_4d_h128", "morse_2d_rht")
        }
        pool = _HaarPool(torch.Generator(device="cuda").manual_seed(2031))
        summary["gaussian_payloads"] = gaussian_payloads(backend, arms, pool)
        save("summary.json", summary)
        generator = torch.Generator(device="cuda").manual_seed(2028)
        dy, w, x = (
            torch.randn(shape, generator=generator, device="cuda").bfloat16()
            for shape in ((512, 1024), (1024, 768), (512, 768))
        )
        for phase, saved in (("dgrad", backend.quantize_forward(w)), ("wgrad", backend.quantize_forward(x))):
            record = run_case(backend, arms, pool, dy, saved, phase, args.synthetic_draws)
            record["name"] = "synthetic-gaussian"
            summary["cases"].append({"name": record["name"], "phase": phase, "file": f"case-{len(summary['cases']):03d}.json"})
            save(summary["cases"][-1]["file"], record)
        for path, manifest in manifests:
            for receipt in manifest["captures"]:
                capture = path.parent / receipt["file"]
                if file_sha256(capture) != receipt["sha256"]:
                    raise ValueError("capture bytes differ from manifest")
                record = torch.load(capture, map_location="cuda:0", weights_only=True)
                dy = record["grad_output"]
                for phase, role in (("dgrad", "weight"), ("wgrad", "input")):
                    result = run_case(backend, arms, pool, dy, NativePayload(**record[role]), phase, args.draws)
                    result["name"] = f"{manifest['anchor']}/{record['module']}"
                    summary["cases"].append({
                        "name": result["name"],
                        "phase": phase,
                        "file": f"case-{len(summary['cases']):03d}.json",
                    })
                    save(summary["cases"][-1]["file"], result)
                del record, dy
        summary["complete"] = True
        save("summary.json", summary)
        print(json.dumps({
            key: summary[key] for key in ("constants_used", "qr_seconds", "gaussian_payloads", "elapsed_seconds")
        }, sort_keys=True), flush=True)
    finally:
        morse.CONSTANTS.clear()
        morse.CONSTANTS.update(saved_constants)


if __name__ == "__main__":
    main()
