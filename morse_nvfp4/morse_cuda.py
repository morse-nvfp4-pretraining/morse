"""Fused Blackwell tcgen05 Morse NVFP4 encoders (csrc/morse/morse.cu).

``pair`` encodes raw dY in both backward orientations from one read; ``single`` encodes one orientation of a BF16
matrix (saved BF16 operands, explicit-seed dY calls); ``requantize`` re-encodes a saved native payload in its
transposed orientation; ``forward`` is the same rule with the identity, U = 0 and c = 1 (the deterministic forward
encoder). Rotations are 128x128 BF16 blocks given as kt = transform.T (natural order: stored = block @ transform),
two independent 64-wide blocks on the diagonal. Inputs may be unpadded (cols % 8 == 0): the kernels read zeros
beyond the valid extent and write payloads padded to 128. Importing this module neither imports torch nor builds CUDA.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

from .quartet2_native import BUILD_FLAGS, NativePayload, source_hashes as native_source_hashes

RULE_IDS = {"1d": 0, "2d": 1, "4d": 2}
PAYLOAD, BF16 = 0, 1
WORKSPACE_HEADER_BYTES = 2048 + 64


def _source_root():
    return Path(__file__).resolve().parent / "csrc" / "morse"


def source_hashes():
    result = native_source_hashes()
    for path in sorted(_source_root().rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            result["morse_nvfp4/csrc/morse/" + path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["morse_nvfp4/morse_cuda.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


@lru_cache(maxsize=1)
def _extension():
    import json
    import torch
    from torch.utils.cpp_extension import load
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("The Morse tcgen05 CUDA kernels require an NVIDIA Blackwell (sm_100a, compute capability 10.0) GPU")
    root = _source_root()
    fingerprint = hashlib.sha256(json.dumps(source_hashes(), sort_keys=True).encode()).hexdigest()[:16]
    flags = {name: list(values) for name, values in BUILD_FLAGS.items()}
    return load(name="morse_" + fingerprint, sources=[str(root / "binding.cpp"), str(root / "morse.cu")],
                **flags, with_cuda=True, verbose=False)


def build_info():
    extension = _extension()
    binary = Path(extension.__file__).resolve()
    return {"source_sha256": source_hashes(), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "binary_path": str(binary)}


def natural_matrix(transform):
    """Transposed BF16 rotation in natural column order (stored = block @ transform)."""
    import torch
    return transform.transpose(-1, -2).to(torch.bfloat16).contiguous()


def natural_matrix16(transform):
    """FP16 copy of the BF16 natural-order transposed rotation (the requantization MMA runs in FP16)."""
    import torch
    return natural_matrix(transform).to(torch.float16)


@lru_cache(maxsize=None)
def identity(device):
    import torch
    return torch.eye(128, dtype=torch.bfloat16, device=device)


_WORKSPACES = {}


def _workspace(device, tiles):
    """Zeroed per (device, stream) workspace reused in stream order: the kernels' completion counter returns to
    zero at the end of every launch; per-CTA maxima and exponent bytes are rewritten."""
    import torch
    nbytes = WORKSPACE_HEADER_BYTES + 32 * tiles
    stream = torch.cuda.current_stream(device)
    key = (device.index, stream.cuda_stream)
    entry = _WORKSPACES.get(key)
    if entry is None or entry[1].numel() < nbytes:
        entry = (stream, torch.zeros((max(nbytes, 1 << 20),), dtype=torch.uint8, device=device))
        _WORKSPACES[key] = entry
    return entry[1]


def _buffers(rows, cols, device):
    import torch
    return (torch.empty((rows, cols // 2), dtype=torch.uint8, device=device),
            torch.empty((rows, cols // 16), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((), dtype=torch.float32, device=device))


def _matrix(matrix):
    import torch
    if (matrix.dtype != torch.bfloat16 or not matrix.is_contiguous() or matrix.ndim != 2
            or matrix.shape[1] % 8 or matrix.data_ptr() % 16):
        raise ValueError("fused Morse encoding needs a contiguous 16-byte-aligned BF16 matrix with columns divisible by 8")
    rows, cols = matrix.shape
    return rows, cols, (rows + 127) // 128 * 128, (cols + 127) // 128 * 128


def _check_rotation(kt, dtype, device):
    if kt.dtype != dtype or tuple(kt.shape) != (128, 128) or not kt.is_contiguous() or kt.device != device:
        raise ValueError("the Morse kernels need a contiguous 128x128 natural-order rotation on the input device")


def pair(matrix, kt, dithers, *, rule, constant, original_shape):
    """Both backward orientations from one read; dithers = (rows, transposed); returns (rows, transposed) payloads."""
    import torch
    rows_valid, cols_valid, rows, cols = _matrix(matrix)
    device = matrix.device
    _check_rotation(kt, torch.bfloat16, device)
    with torch.cuda.device(device):
        outputs = (_buffers(rows, cols, device), _buffers(cols, rows, device))
        bases = [2.0 ** d for d in dithers]
        workspace = _workspace(device, (rows // 128) * (cols // 128))
        _extension().pair(*(t.data_ptr() for t in outputs[0]), *(t.data_ptr() for t in outputs[1]), workspace.data_ptr(),
                          kt.data_ptr(), matrix.data_ptr(), rows_valid, cols_valid,
                          bases[0], 2.0 ** -dithers[0], bases[0] / constant, bases[1], 2.0 ** -dithers[1], bases[1] / constant,
                          RULE_IDS[rule], rows, cols, torch.cuda.current_stream(device).cuda_stream)
    original = tuple(original_shape)
    return (NativePayload(*outputs[0], original, (rows, cols)),
            NativePayload(*outputs[1], tuple(reversed(original)), (cols, rows)))


def single(matrix, kt, dither, *, rule, constant, original_shape, transposed):
    """One orientation of a BF16 matrix: rows (groups along columns) or transposed (groups along rows)."""
    import torch
    rows_valid, cols_valid, rows, cols = _matrix(matrix)
    device = matrix.device
    _check_rotation(kt, torch.bfloat16, device)
    shape = (cols, rows) if transposed else (rows, cols)
    with torch.cuda.device(device):
        data, scales, tensor_scale = _buffers(*shape, device)
        base = 2.0 ** dither
        workspace = _workspace(device, (rows // 128) * (cols // 128))
        _extension().single(data.data_ptr(), scales.data_ptr(), tensor_scale.data_ptr(), workspace.data_ptr(), kt.data_ptr(),
                            matrix.data_ptr(), 0, 0, rows_valid, cols_valid, base, 2.0 ** -dither, base / constant,
                            RULE_IDS[rule], BF16, bool(transposed), rows, cols, torch.cuda.current_stream(device).cuda_stream)
    original = tuple(original_shape)
    return NativePayload(data, scales, tensor_scale, tuple(reversed(original)) if transposed else original, shape)


def requantize(payload, kt16, dither, *, rule, constant):
    """Decode, transpose, rotate (tcgen05) and encode a saved native payload in one pass."""
    import torch
    rows, cols = payload.padded_shape
    device = payload.data.device
    _check_rotation(kt16, torch.float16, device)
    with torch.cuda.device(device):
        data, scales, tensor_scale = _buffers(cols, rows, device)
        base = 2.0 ** dither
        workspace = _workspace(device, (rows // 128) * (cols // 128))
        _extension().single(data.data_ptr(), scales.data_ptr(), tensor_scale.data_ptr(), workspace.data_ptr(), kt16.data_ptr(),
                            payload.data.data_ptr(), payload.scales.data_ptr(), payload.tensor_scale.data_ptr(), rows, cols,
                            base, 2.0 ** -dither, base / constant, RULE_IDS[rule], PAYLOAD, True, rows, cols,
                            torch.cuda.current_stream(device).cuda_stream)
    return NativePayload(data, scales, tensor_scale, tuple(reversed(payload.original_shape)), (cols, rows))


def forward(matrix, *, rule, original_shape):
    """Deterministic forward encoder: groups along the columns, no rotation (exact identity MMA), U = 0, c = 1;
    the tensor scale is the power of two that fits the largest chosen scale into E4M3."""
    return single(matrix, identity(matrix.device), 0.0, rule=rule, constant=1.0, original_shape=original_shape,
                  transposed=False)
