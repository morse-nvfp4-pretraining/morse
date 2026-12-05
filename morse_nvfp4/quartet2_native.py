"""Quartet II CUDA backend (Four Over Six forward + RHT-128 MS-EDEN backward) and NVFP4 payload container.

Importing this module never initializes CUDA or compiles an extension.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

VENDOR_COMMIT = "5f2a47e8f464b17ef4b1cac78db8d14edd1f3f7d"
GRID_MAX = 6.0 / ((17.0 / 16.0) * 0.93)
CUDA_ARCH = "sm_100a"
RECIPE_ID = "quartet2-native-padded-v1"
BACKEND_MODES = ("reference", "optimized")
# PyTorch disables BF16 conversion operators by default; the vendored CUDA kernels require them.
BUILD_FLAGS = dict(extra_cflags=["-O3", "-std=c++20"],
                   extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_100a,code=sm_100a",
                                     "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"],
                   extra_ldflags=["-lcuda"])


def recipe_settings():
    return dict(
        recipe_id=RECIPE_ID,
        id=RECIPE_ID,
        vendor_url="https://github.com/IST-DASLab/Quartet-II",
        vendor_commit=VENDOR_COMMIT,
        fp4_grid_max=6 / ((17 / 16) * 0.93),
        forward="four_over_six_native_cuda",
        forward_weight_cache="disabled_fresh_quantization_per_forward",
        backward="both_operands_of_dgrad_and_wgrad",
        rotation="fresh_shared_per_linear_backward_signed_hadamard_128_bf16_inputs_fp32_accumulation",
        padding="zero_to_next128_both_dimensions_crop_only_noncontracting_payload_rows",
        temporary_scales="e8m4_rtz_then_bf16_corrected",
        final_scale="maximum_corrected_scale/256",
        sr="16bit_philox_normal_e4m3_deterministic_subnormal_with_row_reused_thresholds",
        rng="torch_default_cuda_signs_and_cpu_seeds",
    )


def padded_shape(shape):
    """Round matrix dimensions up to multiples of 128 without changing logical parameter shapes."""
    if len(shape) != 2 or any(type(n) is not int or n <= 0 or n % 16 for n in shape):
        raise ValueError("NVFP4 matrices require positive dimensions divisible by 16")
    result = tuple((n + 127) // 128 * 128 for n in shape)
    if result[0] * result[1] > 2**31 - 1:
        raise ValueError("NVFP4 tensor exceeds int32 indexing limit")
    return result


@dataclass(frozen=True)
class NativePayload:
    data: object
    scales: object
    tensor_scale: object
    original_shape: tuple[int, int]
    padded_shape: tuple[int, int]

    @property
    def shape(self):
        return self.padded_shape

    @property
    def cropped_data(self):
        """Keep padded contraction K; crop only noncontracting physical rows."""
        return self.data[:self.original_shape[0]]


@dataclass
class Rotation:
    h: object
    gradient_key: object = None
    gradient_source: object = None
    padded_gradient: object = None


def _source_root():
    return Path(__file__).resolve().parent / "csrc" / "quartet2"


def source_hashes():
    root = _source_root()
    paths = sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    result = {"morse_nvfp4/csrc/quartet2/" + str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in paths}
    result["morse_nvfp4/quartet2_native.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


@lru_cache(maxsize=1)
def _load_extension():
    import torch
    from torch.utils.cpp_extension import load
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("The Quartet II CUDA backend requires an NVIDIA Blackwell (sm_100a, compute capability 10.0) GPU")
    root = _source_root()
    sources = [root / name for name in ("binding.cpp", "round_four_six.cu", "rht128_eden.cu",
                                       "rht128_requant.cu", "eden_convert_scales.cu")]
    fingerprint = hashlib.sha256(json.dumps(source_hashes(), sort_keys=True).encode()).hexdigest()[:16]
    flags = {name: list(values) for name, values in BUILD_FLAGS.items()}
    return load(name="quartet2_native_" + fingerprint, sources=[str(p) for p in sources],
                **flags, with_cuda=True, verbose=False)


@lru_cache(maxsize=1)
def _compiler_versions():
    import os
    import shlex
    import subprocess
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    def version(command):
        return subprocess.check_output(command + ["--version"], text=True, stderr=subprocess.STDOUT).strip()

    return dict(cuda_nvcc=version([str(Path(CUDA_HOME) / "bin/nvcc")]),
                host_cxx=version(shlex.split(os.environ.get("CXX", "c++"))),
                torch=torch.__version__, cuda_runtime=torch.version.cuda)


def build_info():
    extension = _load_extension()
    binary = Path(extension.__file__).resolve()
    return dict(vendor_commit=VENDOR_COMMIT, cuda_arch=CUDA_ARCH, source_sha256=source_hashes(),
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), binary_path=str(binary),
                build_flags=BUILD_FLAGS, compiler_versions=_compiler_versions(),
                build_ninja_sha256=hashlib.sha256((binary.parent / "build.ninja").read_bytes()).hexdigest(),
                build_ninja=(binary.parent / "build.ninja").read_text())


class Quartet2NativeBackend:
    def __init__(self, device, *, mode="optimized"):
        if mode not in BACKEND_MODES:
            raise ValueError("Quartet II backend must be reference or optimized")
        self.mode = mode
        self._scratch_by_stream = {}
        import torch
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Quartet II native encoding requires CUDA")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(self.device):
            self.extension = _load_extension()
            had = [[(-1.0 if (i & j).bit_count() & 1 else 1.0) / (128**0.5)
                    for j in range(128)] for i in range(16)]
            self.hadamard = torch.tensor(had, dtype=torch.bfloat16, device=self.device)
            if self.mode == "optimized":
                self.negative_hadamard = -self.hadamard

    def build_info(self):
        return build_info()

    def _stream(self):
        import torch
        return torch.cuda.current_stream(self.device).cuda_stream

    def _matrix(self, value):
        import torch
        if value.ndim != 2 or value.dtype != torch.bfloat16 or value.device != self.device:
            raise ValueError("Quartet II input must be a BF16 matrix on the backend device")
        shape = tuple(value.shape)
        padded = padded_shape(shape)
        if shape == padded:
            return value.contiguous(), shape
        if self.mode == "reference":
            result = torch.zeros(padded, dtype=value.dtype, device=value.device)
            result[:shape[0], :shape[1]].copy_(value)
        else:
            result = torch.empty(padded, dtype=value.dtype, device=value.device)
            if padded[1] != shape[1]:
                torch.cat((value, value.new_zeros((shape[0], padded[1] - shape[1]))), 1, out=result[:shape[0]])
            else:
                result[:shape[0]].copy_(value)
            if padded[0] != shape[0]:
                result[shape[0]:].zero_()
        return result, shape

    def _output(self, shape, original):
        import torch
        rows, cols = shape
        return NativePayload(torch.empty((rows, cols // 2), dtype=torch.uint8, device=self.device),
                             torch.empty((rows, cols // 16), dtype=torch.float8_e4m3fn, device=self.device),
                             torch.empty((), dtype=torch.float32, device=self.device), tuple(original), tuple(shape))

    def _scratch(self, shape):
        import torch
        count = shape[0] * shape[1] // 16
        if self.mode == "reference":
            return (torch.empty((count,), dtype=torch.bfloat16, device=self.device),
                    torch.empty((), dtype=torch.uint32, device=self.device))
        stream = torch.cuda.current_stream(self.device)
        key = stream.cuda_stream
        entry = self._scratch_by_stream.get(key)
        if entry is None or entry[1].numel() < count:
            entry = (stream, torch.empty((count,), dtype=torch.bfloat16, device=self.device),
                     torch.empty((), dtype=torch.uint32, device=self.device))
            self._scratch_by_stream[key] = entry
        return entry[1], entry[2]

    def _rotation(self, rotation):
        import torch
        if (not isinstance(rotation, Rotation) or rotation.h.shape != (16, 128) or
                rotation.h.dtype != torch.bfloat16 or rotation.h.device != self.device or
                not rotation.h.is_contiguous()):
            raise ValueError("Quartet II requires its shared BF16 H128 rotation")

    @staticmethod
    def _seed(seed):
        import torch
        if seed is None:
            return int(torch.randint(0, 2**32, (), dtype=torch.int64))
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Quartet II seed must be a uint32 integer")
        return seed

    def rotate(self, *, signs=None):
        """One fresh signed-Hadamard-128 rotation per linear backward, shared by all four encodes."""
        import torch
        with torch.cuda.device(self.device), torch.no_grad():
            if signs is None:
                bits = torch.randint(0, 2, (128,), device=self.device, dtype=torch.bfloat16)
                if self.mode == "optimized":
                    return Rotation(torch.addcmul(self.negative_hadamard, self.hadamard,
                                                  bits[None, :], value=2))
                signs = bits * 2 - 1
            elif signs.shape != (128,) or signs.dtype != torch.bfloat16 or signs.device != self.device:
                raise ValueError("Explicit rotation signs must be a BF16 CUDA vector of length 128")
            return Rotation((self.hadamard * signs[None, :]).contiguous())

    def quantize_forward(self, value, *, amax=None, four_over_six=True):
        """Packed Four Over Six forward; saved payload feeds fused packed requantization."""
        import torch
        with torch.cuda.device(self.device), torch.no_grad():
            x, original = self._matrix(value)
            if amax is None:
                amax = (x.abs().amax().float() if self.mode == "reference" else
                        torch.linalg.vector_norm(x, ord=float("inf"), dtype=torch.float32))
            if amax.device != self.device or amax.dtype != torch.float32 or amax.numel() != 1:
                raise ValueError("Forward absmax must be one FP32 CUDA value")
            output = self._output(tuple(x.shape), original)
            self.extension.forward(output.data.data_ptr(), output.scales.data_ptr(), output.tensor_scale.data_ptr(),
                                   x.data_ptr(), amax.data_ptr(), *x.shape, bool(four_over_six), self._stream())
            return output

    def quantize_gradient(self, value, rotation, *, transpose=False, seed=None):
        """Fused RHT-128 + MS-EDEN for raw dY in either backward orientation."""
        import torch
        self._rotation(rotation)
        with torch.cuda.device(self.device), torch.no_grad():
            key = (value.data_ptr(), tuple(value.shape), tuple(value.stride()))
            if rotation.gradient_key == key:
                x, original = rotation.padded_gradient, tuple(value.shape)
            else:
                x, original = self._matrix(value)
                rotation.gradient_key, rotation.gradient_source, rotation.padded_gradient = key, value, x
            shape = tuple(reversed(x.shape)) if transpose else tuple(x.shape)
            original = tuple(reversed(original)) if transpose else original
            output = self._output(shape, original)
            scratch, maximum = self._scratch(shape)
            self.extension.gradient(output.data.data_ptr(), output.scales.data_ptr(), output.tensor_scale.data_ptr(),
                                    scratch.data_ptr(), maximum.data_ptr(), rotation.h.data_ptr(), x.data_ptr(),
                                    self._seed(seed), GRID_MAX, *x.shape, bool(transpose), self._stream())
            return output

    def quantize_saved(self, value, rotation, *, seed=None):
        """RHT-128 + MS-EDEN of a BF16 saved operand (W for Dgrad, X for Wgrad) in transposed orientation."""
        import torch
        self._rotation(rotation)
        with torch.cuda.device(self.device), torch.no_grad():
            x, original = self._matrix(value)
            output = self._output(tuple(reversed(x.shape)), tuple(reversed(original)))
            scratch, maximum = self._scratch(output.shape)
            self.extension.gradient(output.data.data_ptr(), output.scales.data_ptr(), output.tensor_scale.data_ptr(),
                                    scratch.data_ptr(), maximum.data_ptr(), rotation.h.data_ptr(), x.data_ptr(),
                                    self._seed(seed), GRID_MAX, *x.shape, True, self._stream())
            return output

    def requantize(self, payload, rotation, *, seed=None):
        """Fused packed dequantize + transpose + RHT-128 + MS-EDEN."""
        import torch
        self._rotation(rotation)
        with torch.cuda.device(self.device), torch.no_grad():
            rows, cols = payload.padded_shape
            if (padded_shape(payload.original_shape) != (rows, cols) or
                    tuple(payload.data.shape) != (rows, cols // 2) or payload.data.dtype != torch.uint8 or
                    tuple(payload.scales.shape) != (rows, cols // 16) or payload.scales.dtype != torch.float8_e4m3fn or
                    payload.tensor_scale.dtype != torch.float32 or payload.tensor_scale.numel() != 1 or
                    any(t.device != self.device or not t.is_contiguous() for t in
                        (payload.data, payload.scales, payload.tensor_scale))):
                raise ValueError("Invalid packed NVFP4 forward payload")
            output = self._output((cols, rows), tuple(reversed(payload.original_shape)))
            scratch, maximum = self._scratch(output.shape)
            self.extension.requantize(output.data.data_ptr(), output.scales.data_ptr(), output.tensor_scale.data_ptr(),
                                      scratch.data_ptr(), maximum.data_ptr(), rotation.h.data_ptr(), payload.data.data_ptr(),
                                      payload.scales.data_ptr(), payload.tensor_scale.data_ptr(), self._seed(seed), GRID_MAX,
                                      rows, cols, self._stream())
            return output


def decode(payload):
    """Reference FP32 decoder for packed NVFP4 payloads (verification and diagnostics only)."""
    import torch
    rows, cols = payload.padded_shape
    ncol = cols // 64
    blocked = payload.scales.reshape(-1, 32, 4, 4)
    logical = blocked.permute(0, 2, 1, 3).reshape(-1, ncol, 128, 4).permute(0, 2, 1, 3)
    scales = logical.reshape(rows, cols // 16).float()
    codes = torch.stack((payload.data & 15, payload.data >> 4), dim=-1).flatten(1).long()
    levels = torch.tensor((0., .5, 1., 1.5, 2., 3., 4., 6.), device=payload.data.device)
    values = levels[codes & 7] * torch.where(codes >= 8, -1., 1.)
    return values * scales.repeat_interleave(16, dim=1) * payload.tensor_scale


def saved_forward_bf16(payload):
    """Decode in the multiplication order used by native requantization: FP32 (E4M3 * tensor_scale) * FP4 -> BF16."""
    import torch
    rows, cols = payload.padded_shape
    blocked = payload.scales.reshape(-1, 32, 4, 4)
    logical = blocked.permute(0, 2, 1, 3).reshape(-1, cols // 64, 128, 4).permute(0, 2, 1, 3)
    scales = logical.reshape(rows, cols // 16).float()
    codes = torch.stack((payload.data & 15, payload.data >> 4), dim=-1).flatten(1).long()
    levels = torch.tensor((0., .5, 1., 1.5, 2., 3., 4., 6.), device=payload.data.device)
    values = levels[codes & 7] * torch.where(codes >= 8, -1., 1.)
    group_scales = scales * payload.tensor_scale
    return (values * group_scales.repeat_interleave(16, dim=1)).to(torch.bfloat16)
