"""Gradient-only MS-EDEN backward (Mosaic NVFP4) and E2M1 reference helpers.

Raw dY keeps the RHT-128 MS-EDEN encoder in both orientations. Saved forward
operands use packed decode -> BF16 -> transpose -> shared H128 -> FP32 Four Over
Six RTN. Importing this module neither imports torch nor initializes CUDA.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

from .quartet2_native import (
    BUILD_FLAGS, CUDA_ARCH, NativePayload, Quartet2NativeBackend, padded_shape,
    source_hashes as native_source_hashes,
)

BACKWARD_MODE = "gradient_eden"
RECIPE_ID = "quartet2-gradient-eden-fos-requant-h128-v1"
NATIVE_H128_ORDER = tuple((i & 0x43) | ((i & 0x0c) << 2) | ((i & 0x30) >> 2)
                          for i in range(128))


def recipe_settings():
    return {
        "recipe_id": RECIPE_ID,
        "backward_mode": BACKWARD_MODE,
        "gradient": "rht128_ms_eden_both_orientations",
        "non_gradient": "saved_forward_packed_transpose_rht128_four_over_six_rtn",
        "rotation": "same_shared_signed_h128_bf16_decode_fp32_accumulation",
        "rotation_output_order": "interleaved_fragment_order",
        "tensor_scale": "actual_rotated_fp32_amax/(6*256); one_for_all_zero",
        "group_scale": "e4m3_rne; six_then_four_minimum_reconstruction_sse",
        "ties": "six",
        "temporary_scales": "none",
        "global_amax": "first_packed_rht_pass; second_identical_pass_encodes",
        "seed": "reserve_parent_cpu_seed_draw; no_requantization_rng",
        "gemms": "native_te",
    }


def _source_root():
    return Path(__file__).resolve().parent / "csrc" / "quartet2_backward"


def source_hashes():
    result = native_source_hashes()
    root = _source_root()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            result["morse_nvfp4/csrc/quartet2_backward/" + str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["morse_nvfp4/quartet2_backward.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


@lru_cache(maxsize=1)
def _load_extension():
    import torch
    from torch.utils.cpp_extension import load
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("Gradient-only EDEN requantization requires an NVIDIA Blackwell (sm_100a, compute capability 10.0) GPU")
    root = _source_root()
    fingerprint = hashlib.sha256(json.dumps(source_hashes(), sort_keys=True).encode()).hexdigest()[:16]
    return load(name="quartet2_gradient_eden_" + fingerprint,
                sources=[str(root / name) for name in ("binding.cpp", "rht128_four_six.cu")],
                **{name: list(values) for name, values in BUILD_FLAGS.items()},
                with_cuda=True, verbose=False)


class GradientEdenBackend(Quartet2NativeBackend):
    """Change only non-gradient backward encoding (Four Over Six RTN); keep raw-dY MS-EDEN."""

    def __init__(self, device, *, mode="optimized"):
        super().__init__(device, mode=mode)
        import torch
        with torch.cuda.device(self.device):
            self.requantization_extension = _load_extension()
        self._requant_maxima = {}

    def build_info(self):
        base = super().build_info()
        binary = Path(self.requantization_extension.__file__).resolve()
        ninja = binary.parent / "build.ninja"
        return {**base, "recipe_id": RECIPE_ID, "backward_mode": BACKWARD_MODE,
                "source_sha256": source_hashes(), "backward_settings": recipe_settings(),
                "requantization_binary_path": str(binary),
                "requantization_binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "requantization_build_ninja_sha256": hashlib.sha256(ninja.read_bytes()).hexdigest(),
                "requantization_build_ninja": ninja.read_text(),
                "requantization_cuda_arch": CUDA_ARCH}

    def _requant_maximum(self):
        import torch
        if self.mode == "reference":
            return torch.empty((), dtype=torch.uint32, device=self.device)
        stream = torch.cuda.current_stream(self.device)
        entry = self._requant_maxima.get(stream.cuda_stream)
        if entry is None:
            entry = (stream, torch.empty((), dtype=torch.uint32, device=self.device))
            self._requant_maxima[stream.cuda_stream] = entry
        return entry[1]

    def requantize(self, payload, rotation, *, seed=None):
        import torch
        self._rotation(rotation)
        with torch.cuda.device(self.device), torch.no_grad():
            if not isinstance(payload, NativePayload):
                raise ValueError("Gradient-only EDEN requires a saved NativePayload")
            rows, cols = payload.padded_shape
            if (padded_shape(payload.original_shape) != (rows, cols) or
                    tuple(payload.data.shape) != (rows, cols // 2) or payload.data.dtype != torch.uint8 or
                    tuple(payload.scales.shape) != (rows, cols // 16) or payload.scales.dtype != torch.float8_e4m3fn or
                    payload.tensor_scale.dtype != torch.float32 or payload.tensor_scale.numel() != 1 or
                    any(t.device != self.device or not t.is_contiguous() for t in
                        (payload.data, payload.scales, payload.tensor_scale))):
                raise ValueError("Invalid packed NVFP4 forward payload")
            output = self._output((cols, rows), tuple(reversed(payload.original_shape)))
            maximum = self._requant_maximum()
            # Reserve the parent CPU seed draw so subsequent raw-dY MS-EDEN calls stay aligned.
            self._seed(seed)
            self.requantization_extension.requantize(
                output.data.data_ptr(), output.scales.data_ptr(), output.tensor_scale.data_ptr(),
                maximum.data_ptr(), rotation.h.data_ptr(), payload.data.data_ptr(),
                payload.scales.data_ptr(), payload.tensor_scale.data_ptr(), rows, cols, self._stream())
            return output


def _logical_scales(payload):
    rows, cols = payload.padded_shape
    return (payload.scales.reshape(-1, 32, 4, 4).permute(0, 2, 1, 3)
            .reshape(-1, cols // 64, 128, 4).permute(0, 2, 1, 3)
            .reshape(rows, cols // 16).float())


def _codes_rne(values):
    import torch
    boundaries = values.new_tensor((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.))
    magnitude = values.abs().contiguous()
    code = torch.bucketize(magnitude, boundaries)
    up = (code.remainder(2) == 1) & (magnitude == boundaries[code.clamp_max(6)])
    return (code + up + 8 * torch.signbit(values)).to(torch.uint8)


def _values(codes):
    import torch
    levels = torch.tensor((0., .5, 1., 1.5, 2., 3., 4., 6.), device=codes.device)
    return levels[(codes & 7).long()] * torch.where(codes >= 8, -1., 1.)


def four_over_six_reference(value, *, original_shape=None, return_four=False):
    """Reference Four Over Six RTN encoder on FP32 inputs."""
    import torch
    if (value.ndim != 2 or value.dtype != torch.float32 or
            tuple(value.shape) != padded_shape(tuple(value.shape)) or not bool(value.isfinite().all())):
        raise ValueError("FOS reference needs a finite padded FP32 matrix")
    rows, cols = value.shape
    original_shape = tuple(value.shape) if original_shape is None else tuple(original_shape)
    if padded_shape(original_shape) != (rows, cols):
        raise ValueError("Original and padded shapes differ")
    groups = value.reshape(rows, cols // 16, 16)
    maxima = groups.abs().amax(-1)
    amax = maxima.max()
    tensor_scale = torch.where(amax == 0, torch.ones_like(amax), amax * (1. / 256) * (1. / 6))

    def candidate(limit):
        scale = (maxima * (1. / limit) / tensor_scale).to(torch.float8_e4m3fn).float()
        effective = torch.where(scale == 0, torch.ones_like(scale), scale) * tensor_scale
        codes = _codes_rne(groups / effective[..., None])
        error = (groups - _values(codes) * (scale * tensor_scale)[..., None]).square().sum(-1)
        return codes, scale, error

    six, scale_six, error_six = candidate(6.)
    four, scale_four, error_four = candidate(4.)
    choose_four = error_four < error_six
    codes = torch.where(choose_four[..., None], four, six).reshape(rows, cols)
    scales = torch.where(choose_four, scale_four, scale_six).to(torch.float8_e4m3fn)
    swizzled = (scales.view(torch.uint8).reshape(rows // 128, 128, cols // 64, 4)
                .permute(0, 2, 1, 3).reshape(-1, 4, 32, 4).permute(0, 2, 1, 3)
                .contiguous().reshape(rows, cols // 16).view(torch.float8_e4m3fn))
    result = NativePayload(codes[:, ::2] | (codes[:, 1::2] << 4), swizzled,
                           tensor_scale, original_shape, (rows, cols))
    return (result, choose_four) if return_four else result


def rotated_reference(payload, rotation):
    """Reference decode + H128 in the interleaved fragment order of the Quartet II CUDA kernels."""
    import torch
    rows, cols = payload.padded_shape
    if tuple(rotation.h.shape) != (16, 128):
        raise ValueError("Reference requires the shared 16x128 H128 matrix")
    codes = torch.stack((payload.data & 15, payload.data >> 4), -1).flatten(1)
    scale = _logical_scales(payload) * payload.tensor_scale
    source = (_values(codes) * scale.repeat_interleave(16, -1)).bfloat16().float().T
    blocks = source.reshape(cols, rows // 128, 8, 16)
    partials = [blocks[..., k, :] @ rotation.h[:, k * 16:(k + 1) * 16].float().T for k in range(8)]
    for stride in (1, 2, 4):
        for first in range(0, 8, 2 * stride):
            for offset in range(stride):
                a, b = partials[first + offset], partials[first + offset + stride]
                partials[first + offset], partials[first + offset + stride] = a + b, a - b
    natural = torch.stack(partials, -2).reshape(cols, rows // 128, 128)
    order = torch.tensor(NATIVE_H128_ORDER, dtype=torch.int64, device=natural.device)
    return natural.index_select(-1, order).reshape(cols, rows).contiguous()
