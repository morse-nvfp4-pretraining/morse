"""Static ablations of the Morse-4d backward encoder on a Blackwell GPU: remove one component at a time.

Arms (every Morse arm divides by the production Morse constant of its rule, as in training):
  morse_4d              full recipe: two Haar(64) blocks, scale shift U ~ U[0, 1), best of four scales
  morse_4d_rht          Haar rotation replaced by the randomized Hadamard transform (native signed H128)
  morse_4d_no_rotation  no rotation
  morse_4d_no_shift     U = 0
  morse_1d              one scale (nearest amax/6) instead of the best of four
  ms_eden               native Quartet II backward encoder, the reference for ratios
  nvidia                NVIDIA's stock NVFP4 backward (TE NVFP4BlockScaling defaults, stock TE quantizers)
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import time
from pathlib import Path

from ..evidence import atomic_json
from . import morse_check
from .common import file_sha256, load_manifest, saved_forward_bf16

ARMS = {  # name: (rotation kind, rule, scale shift)
    "morse_4d": ("haar64", "4d", True),
    "morse_4d_rht": ("rht", "4d", True),
    "morse_4d_no_rotation": ("identity", "4d", True),
    "morse_4d_no_shift": ("haar64", "4d", False),
    "morse_1d": ("haar64", "1d", True),
}


def arms(backend):
    """run_case arms: (kind, gradient encoder, saved-operand requantizer); U = 0 is seed 0."""
    from .. import morse

    def arm(kind, rule, shift):
        seed = None if shift else 0
        return (
            kind,
            lambda dy, rotation, transpose: morse.quantize_gradient(
                backend, dy, rotation, transpose=transpose, seed=seed, rule=rule, implementation="torch"),
            lambda saved, rotation: morse.requantize(
                backend, saved, rotation, seed=seed, rule=rule, implementation="torch"),
        )

    result = {"ms_eden": morse_check._arms(backend)["ms_eden"]}
    result.update({name: arm(*spec) for name, spec in ARMS.items()})
    return result


def with_identity(rotations, pool64, extra=None):
    """morse_check._rotations plus an identity kind and any fixed extra kinds."""
    def wrapped(backend, pool, pool64_=None):
        import torch
        from ..quartet2_native import Rotation
        result = rotations(backend, pool, pool64_ or pool64)
        eye = torch.eye(128, device=backend.device)
        result["identity"] = (Rotation(eye.bfloat16()), eye, eye)
        result.update(extra or {})
        return result
    return wrapped


FP4 = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)


class _Decoded:
    """A payload that is not a Quartet II one: it decodes itself."""

    def __init__(self, decode):
        self.decode = decode


def with_decoded(decode):
    """quartet2_native.decode that also accepts _Decoded payloads."""
    def wrapped(payload):
        return payload.decode() if isinstance(payload, _Decoded) else decode(payload)
    return wrapped


@contextmanager
def patched_eval_hooks(*, pool64=None, extra_frames=None, patch_rotations=True):
    """Temporarily extend morse_check._rotations and quartet2_native.decode, restoring both on exit."""
    from .. import quartet2_native
    orig_rotations = morse_check._rotations
    orig_decode = quartet2_native.decode
    if patch_rotations:
        morse_check._rotations = with_identity(orig_rotations, pool64, extra_frames)
    quartet2_native.decode = with_decoded(orig_decode)
    try:
        yield
    finally:
        morse_check._rotations = orig_rotations
        quartet2_native.decode = orig_decode


class Nvidia:
    """NVIDIA's stock NVFP4 backward (TE NVFP4BlockScaling defaults) with stock TE quantizers, decoded to FP32."""

    def __init__(self, backend):
        import torch
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
        self.backend = backend
        self.gradient = NVFP4Quantizer(
            rowwise=True, columnwise=True, with_rht=True, with_post_rht_amax=True, stochastic_rounding=True
        )
        self.input = NVFP4Quantizer(
            rowwise=True, columnwise=True, with_rht=True, with_post_rht_amax=True, stochastic_rounding=False
        )
        for quantizer in (self.gradient, self.input):
            quantizer.internal, quantizer.optimize_for_gemm = True, False
        self.transform = torch.block_diag(*[self.gradient.rht_matrix.float()] * 8)
        self.grid = torch.tensor(FP4, device=backend.device)

    def _decode(self, storage, rowwise):
        import torch
        data, scale_inv, amax = (
            (storage._rowwise_data, storage._rowwise_scale_inv, storage._amax_rowwise)
            if rowwise
            else (storage._columnwise_data, storage._columnwise_scale_inv, storage._amax_columnwise)
        )
        rows, packed = data.shape
        codes = torch.stack((data & 15, data >> 4), -1).reshape(rows, packed * 2).long()
        scales = scale_inv.view(torch.float8_e4m3fn).float()[:rows, :packed * 2 // 16]
        e4m3_max = getattr(storage, "_nvfp4_e4m3_max", 448)
        return self.grid[codes] * scales.repeat_interleave(16, 1) * (amax.float() / (6 * e4m3_max))

    def rows(self, value, quantizer):
        """value encoded along its last dimension, no transform (TE's rowwise payload)."""
        storage = quantizer.quantize_impl(value.contiguous())
        return _Decoded(lambda: self._decode(storage, True))

    def columns(self, value, quantizer):
        """value.T encoded along value's rows after the 16-point transform (TE's columnwise payload)."""
        storage = quantizer.quantize_impl(value.contiguous())
        return _Decoded(lambda: self._decode(storage, False))

    def selfcheck(self, generator):
        """Verify decoder against TE's dequantize, columnwise frame orientation, and fresh SR draws."""
        import torch
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
        x = torch.randn((256, 512), generator=generator, device=self.backend.device).bfloat16()
        stock = NVFP4Quantizer(rowwise=True, columnwise=False)(x).dequantize(dtype=torch.float32)
        ours = self.rows(x, self.input).decode()
        columns, exact = self.columns(x, self.input).decode(), x.float().T
        relative = lambda t: float(
            (columns - (exact.reshape(-1, 128) @ t).reshape(exact.shape)).square().sum() / exact.square().sum()
        )
        fits = {"as_built": relative(self.transform), "transposed": relative(self.transform.T)}
        if fits["transposed"] < fits["as_built"]:
            self.transform = self.transform.T.contiguous()
        first, second = (self.rows(x, self.gradient).decode() for _ in range(2))
        result = {
            "rowwise_max_relative_difference_vs_te_dequantize": float((stock - ours).abs().max() / stock.abs().max()),
            "columnwise_relative_mse_by_frame": fits,
            "frame": min(fits, key=fits.get),
            "sr_differing_fraction_between_two_draws": float((first != second).float().mean()),
        }
        if (result["rowwise_max_relative_difference_vs_te_dequantize"] > 1e-5
                or min(fits.values()) > .05
                or result["sr_differing_fraction_between_two_draws"] == 0):
            raise RuntimeError(f"NVIDIA stock decoder does not reproduce TE: {result}")
        return result

    def arm(self, phase):
        """run_case arm for one phase: (frame kind, gradient encoder, saved-operand requantizer)."""
        if phase == "dgrad":
            return (
                "identity",
                lambda dy, rotation, transpose: self.rows(self._padded(dy, transpose), self.gradient),
                lambda saved, rotation: _Decoded(lambda: saved_forward_bf16(saved).T.float()),
            )
        return (
            "nv_rht16",
            lambda dy, rotation, transpose: self.columns(self._padded(dy, not transpose), self.gradient),
            lambda saved, rotation: self.columns(saved_forward_bf16(saved), self.input),
        )

    def _padded(self, value, transpose):
        padded, _ = self.backend._matrix(value)
        return padded.T if transpose else padded

    def frame(self):
        return {"nv_rht16": (None, self.transform, self.transform.T.contiguous())}


def battery(generator, constants, *, draws=1 << 16, chunk=4096, device="cuda", nvidia=None):
    """Mean un-rotated decode of each structured block over fresh draws, per Morse arm (and optional NVIDIA)."""
    import torch
    from .. import morse
    inputs = {name: x.to(device) for name, x in morse_check.battery_inputs(generator, device=device).items()}
    names = list(ARMS) + (["nvidia_dgrad", "nvidia_wgrad"] if nvidia is not None else [])
    moments = {arm: {name: morse_check._Moments(x) for name, x in inputs.items()} for arm in names}
    sylvester = torch.tensor(
        [[-1. if bin(i & j).count("1") % 2 else 1. for j in range(128)] for i in range(128)],
        device=device,
    ) / math.sqrt(128)
    for _ in range(draws // chunk):
        haar = morse.rotations(chunk, device, generator, 64)
        signs = torch.randint(0, 2, (chunk, 128), generator=generator, device=device).float() * 2 - 1
        for name, x in inputs.items():
            dither = torch.rand(chunk, generator=generator, device=device)
            frames = {
                "haar64": (torch.einsum("i,nij->nj", x, haar), lambda d: torch.einsum("nj,nij->ni", d, haar)),
                "rht": ((x * signs) @ sylvester, lambda d: (d @ sylvester) * signs),
                "identity": (x.expand(chunk, -1), lambda d: d),
            }
            for arm, (kind, rule, shift) in ARMS.items():
                rotated, back = frames[kind]
                decoded = morse.dequantize_rows(rotated, dither if shift else torch.zeros_like(dither), rule) / constants[rule]
                moments[arm][name].add(back(decoded))
            if nvidia is not None:
                rows = x.bfloat16().expand(chunk, -1).contiguous()
                moments["nvidia_dgrad"][name].add(nvidia.rows(rows, nvidia.gradient).decode())
                moments["nvidia_wgrad"][name].add(nvidia.columns(rows.T, nvidia.gradient).decode() @ nvidia.transform.T)
    return {arm: {name: entry.result() for name, entry in values.items()} for arm, values in moments.items()}


SHAPES = ((32768, 1024), (32768, 3584), (32768, 8224))  # raw dY of Qwen3.5-0.8B linears at MBS 4 x 8192 tokens


def timing(backend, *, repeats=20):
    """Encode seconds per ingredient on the fused kernels: both raw-dY orientations per call."""
    import torch
    from .. import morse, morse_cuda
    generator = torch.Generator(device="cuda").manual_seed(2033)
    haar = morse.rotations(1, "cuda", generator, 64).bfloat16()[0]
    native = backend.rotate()
    signed = morse_check._rotations(backend, None)["rht"][1].bfloat16()
    transforms = {"haar64": haar, "rht": signed, "identity": torch.eye(128, device="cuda").bfloat16()}
    rows = []
    for shape in SHAPES:
        dy = torch.randn(shape, generator=generator, device="cuda").bfloat16()
        matrix = morse._matrix(dy)
        row = {
            "shape": list(shape),
            "ms_eden": morse_check._cuda_seconds(
                lambda: (backend.quantize_gradient(dy, native), backend.quantize_gradient(dy, native, transpose=True)),
                repeats,
            ),
        }
        for kind, transform in transforms.items():
            kt = morse_cuda.natural_matrix(transform.float())
            for rule in morse.RULES:
                row[f"morse_{rule}_{kind}"] = morse_check._cuda_seconds(
                    lambda: morse_cuda.pair(
                        matrix, kt, (0.3, 0.7), rule=rule, constant=morse.CONSTANTS[rule], original_shape=tuple(shape)
                    ),
                    repeats,
                )
        rows.append(row)
        del dy, matrix
    draws = {
        "haar64_pool_of_1024": morse_check._cuda_seconds(lambda: morse.rotations(1024, "cuda", generator, 64), 5, 1),
        "rht_signs": morse_check._cuda_seconds(lambda: backend.rotate(), repeats),
    }
    draws["haar64_per_rotation"] = draws["haar64_pool_of_1024"] / 1024
    return {"seconds": rows, "rotation_draw_seconds": draws}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-manifest", type=Path, action="append", default=[])
    parser.add_argument("--battery-draws", type=int, default=1 << 16)
    parser.add_argument("--draws", type=int, default=128)
    parser.add_argument("--synthetic-draws", type=int, default=2048)
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args(argv)
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("Morse ablation checks require a Blackwell (SM 10.0) CUDA GPU")
    if args.timing_only:
        from ..quartet2_native import Quartet2NativeBackend
        args.output.mkdir(parents=True, exist_ok=False)
        backend = Quartet2NativeBackend(torch.device("cuda", 0), mode="optimized")
        result = {
            "timing": timing(backend),
            "build": {key: value for key, value in backend.build_info().items() if key != "build_ninja"},
        }
        atomic_json(args.output / "timing.json", result)
        print(json.dumps(result["timing"], sort_keys=True), flush=True)
        return
    from .. import morse
    from ..quartet2_native import NativePayload, Quartet2NativeBackend
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(2027)
    torch.cuda.manual_seed(2027)
    args.output.mkdir(parents=True, exist_ok=False)
    backend = Quartet2NativeBackend(torch.device("cuda", 0), mode="optimized")
    manifests = [load_manifest(path) for path in args.capture_manifest]
    pool = morse_check._HaarPool(torch.Generator(device="cuda").manual_seed(2031))
    pool64 = morse_check._HaarPool(torch.Generator(device="cuda").manual_seed(2032), block=64)
    nvidia = Nvidia(backend)
    selfcheck = nvidia.selfcheck(torch.Generator(device="cuda").manual_seed(2034))
    print(json.dumps({"nvidia_selfcheck": selfcheck}, sort_keys=True), flush=True)
    encoders = arms(backend)
    stock = {phase: nvidia.arm(phase) for phase in ("dgrad", "wgrad")}
    summary = {
        "arms": {name: dict(zip(("rotation", "rule", "scale_shift"), spec)) for name, spec in ARMS.items()},
        "nvidia": {
            "dgrad": "TE rowwise stochastic rounding of dY x the forward weight payload reused",
            "wgrad": (
                "TE fixed-sign 16-point Hadamard along tokens; stochastic rounding of dY, "
                "nearest rounding of the saved input requantized from its forward decode"
            ),
            "selfcheck": selfcheck,
        },
        "constants_used": dict(morse.CONSTANTS),
        "args": {k: str(v) for k, v in vars(args).items()},
        "build": {key: value for key, value in backend.build_info().items() if key != "build_ninja"},
        "manifests": {str(path): file_sha256(path) for path, _ in manifests},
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

    with patched_eval_hooks(pool64=pool64, extra_frames=nvidia.frame()):
        generator = torch.Generator(device="cuda").manual_seed(2030)
        summary["gaussian_payloads"] = morse_check.gaussian_payloads(
            backend, {**encoders, "nvidia_dgrad": stock["dgrad"], "nvidia_wgrad": stock["wgrad"]}, pool
        )
        save("summary.json", summary)
        print(json.dumps(summary["gaussian_payloads"], sort_keys=True), flush=True)
        summary["flatness_4d"] = morse_check.flatness("4d", morse.CONSTANTS["4d"], generator)
        save("summary.json", summary)
        record = battery(generator, morse.CONSTANTS, draws=args.battery_draws, nvidia=nvidia)
        summary["battery"] = record
        save("battery.json", record)
        print(json.dumps({
            arm: {name: [round(v["along_bias"] * 100, 4), round(v["orthogonal_bias"] * 100, 4)]
                  for name, v in values.items()}
            for arm, values in record.items()
        }, sort_keys=True), flush=True)
        generator = torch.Generator(device="cuda").manual_seed(2028)
        dy, w, x = (
            torch.randn(shape, generator=generator, device="cuda").bfloat16()
            for shape in ((512, 1024), (1024, 768), (512, 768))
        )
        for phase, saved in (("dgrad", backend.quantize_forward(w)), ("wgrad", backend.quantize_forward(x))):
            record = morse_check.run_case(
                backend, {**encoders, "nvidia": stock[phase]}, pool, dy, saved, phase,
                args.synthetic_draws, pool64=pool64,
            )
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
                    result = morse_check.run_case(
                        backend, {**encoders, "nvidia": stock[phase]}, pool, dy,
                        NativePayload(**record[role]), phase, args.draws, pool64=pool64,
                    )
                    result["name"] = f"{manifest['anchor']}/{record['module']}"
                    summary["cases"].append({
                        "name": result["name"],
                        "phase": phase,
                        "file": f"case-{len(summary['cases']):03d}.json",
                    })
                    save(summary["cases"][-1]["file"], result)
        summary["complete"] = True
        save("summary.json", summary)


if __name__ == "__main__":
    main()
