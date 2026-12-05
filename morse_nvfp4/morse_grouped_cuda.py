"""Fused Blackwell tcgen05 Morse NVFP4 encoders with in-kernel TE amax and C++ storage construction.

Each dense matrix is encoded as one segment (``dense_*``), bit-identical to ``morse_cuda``, while computing
Transformer Engine's ``amax`` in-kernel and constructing ``NVFP4TensorStorage`` in C++ to minimize host overhead.
Also supports multi-segment encoding (up to 64 segments per launch) and device-memory dither units for CUDA graphs.
Importing this module neither imports torch nor builds CUDA.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
import hashlib
from pathlib import Path

from .morse_cuda import RULE_IDS, identity, source_hashes as dense_source_hashes
from .quartet2_native import BUILD_FLAGS, NativePayload

MAX_SEGMENTS = 64
WORKSPACE_TILES = 1 << 18
TENSOR_FIELDS = frozenset({"_rowwise_data", "_rowwise_scale_inv", "_amax_rowwise",
                           "_columnwise_data", "_columnwise_scale_inv", "_amax_columnwise"})


def _source_root():
    return Path(__file__).resolve().parent / "csrc" / "morse_grouped"


def source_hashes():
    result = dense_source_hashes()
    for path in sorted(_source_root().rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            result["morse_nvfp4/csrc/morse_grouped/" + path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    result["morse_nvfp4/morse_grouped_cuda.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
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
    return load(name="morse_grouped_" + fingerprint, sources=[str(root / "binding.cpp"), str(root / "grouped.cu")],
                **flags, with_cuda=True, verbose=False)


def build_info():
    extension = _extension()
    binary = Path(extension.__file__).resolve()
    return {"source_sha256": source_hashes(), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "binary_path": str(binary)}


def storage_fields(storage_type, fp4_dtype, **options):
    """Template ``__dict__`` produced by TE's NVFP4TensorStorage constructor for swizzled BF16-facing operands."""
    import torch
    unset = storage_type(None, None, None, None, None, None, fp4_dtype, None, True, fake_dtype=torch.bfloat16, **options)
    fields = dict(vars(unset))
    if not TENSOR_FIELDS <= set(fields) or any(fields[k] is not None for k in TENSOR_FIELDS):
        raise RuntimeError("TE NVFP4TensorStorage fields changed")
    return fields


def units(dithers, constant):
    """Device dither units of U values (float64 tensor of any leading shape): float32 (..., 3) = (2**U, 2**-U, 2**U / c)."""
    import torch
    if not isinstance(dithers, torch.Tensor) or dithers.dtype != torch.float64:
        raise TypeError("Morse device units take a float64 tensor of dithers")
    base = torch.exp2(dithers)
    divisor = torch.full((), float(constant), dtype=torch.float64, device=dithers.device)
    return torch.stack((base, torch.exp2(-dithers), base / divisor), dim=-1).float()


def prepare_workspace(tiles=WORKSPACE_TILES, *, device=None, stream=None):
    """Allocate and zero the per-stream workspace ahead of CUDA graph capture."""
    import torch
    if stream is None:
        stream = torch.cuda.current_stream(device)
    with torch.cuda.stream(stream):
        return _extension().prepare_workspace(int(tiles))


def block_starts(rows):
    starts, total = [], 0
    for count in rows:
        if type(count) is not int or count < 0:
            raise ValueError("segment rows must be non-negative integers")
        starts.append(total)
        total += (count + 127) // 128
    return tuple(starts + [total])


@dataclass(frozen=True)
class GroupedPayload:
    data: object
    scales: object
    tensor_scale: object
    amax: object
    rows: tuple
    cols: int
    transposed: bool

    @cached_property
    def starts(self):
        return block_starts(self.rows)

    @property
    def padded_cols(self):
        return (self.cols + 127) // 128 * 128

    def operand(self):
        return self.data, self.scales, self.amax, self.transposed

    def segment(self, e):
        starts, cols = self.starts, self.padded_cols
        begin, end = 128 * starts[e], 128 * starts[e + 1]
        if self.transposed:
            data = self.data[begin * cols // 2:end * cols // 2].view(cols, (end - begin) // 2)
            scales = self.scales[begin * cols // 16:end * cols // 16].view(cols, (end - begin) // 16)
            return NativePayload(data, scales, self.tensor_scale[e], (self.cols, self.rows[e]), (cols, end - begin))
        return NativePayload(self.data[begin:end], self.scales[begin:end], self.tensor_scale[e],
                             (self.rows[e], self.cols), (end - begin, cols))


@dataclass(frozen=True)
class SegmentPayload(NativePayload):
    """Dense matrix encoded as one segment: NativePayload with in-kernel TE amax and orientation."""
    amax: object = None
    transposed: bool = False


def _payload(outputs, rows, cols, transposed):
    return GroupedPayload(*outputs, rows, cols, transposed)


def _segment(outputs, rows, cols, transposed):
    data, scales, tensor_scale, amax = outputs
    padded_rows, padded_cols = (rows + 127) // 128 * 128, (cols + 127) // 128 * 128
    if transposed:
        return SegmentPayload(data.view(padded_cols, padded_rows // 2), scales.view(padded_cols, padded_rows // 16),
                              tensor_scale, (cols, rows), (padded_cols, padded_rows), amax, True)
    return SegmentPayload(data, scales, tensor_scale, (rows, cols), (padded_rows, padded_cols), amax, False)


def _inputs(matrices, splits):
    if splits is not None:
        rows = tuple(int(n) for n in splits)
        return [matrices], list(rows), rows, int(matrices.shape[-1])
    matrices = list(matrices)
    return matrices, [], tuple(int(m.shape[0]) for m in matrices), int(matrices[0].shape[-1])


def _host(dithers, units):
    return [] if units is not None else [float(v) for v in dithers]


def pair(matrices, kt, dithers, *, rule, constant, splits=None, units=None):
    xs, cut, rows, cols = _inputs(matrices, splits)
    d0, d1 = (None, None) if units is not None else dithers
    out = _extension().pair(xs, cut, kt, _host(d0, units), _host(d1, units), RULE_IDS[rule], constant, units)
    return _payload(out[:4], rows, cols, False), _payload(out[4:], rows, cols, True)


def single(matrices, kt, dithers, *, rule, constant, transposed, splits=None, units=None):
    xs, cut, rows, cols = _inputs(matrices, splits)
    out = _extension().single(xs, cut, kt, _host(dithers, units), RULE_IDS[rule], constant, bool(transposed), units)
    return _payload(out, rows, cols, bool(transposed))


def requantize(payload, kt16, dithers, *, rule, constant, units=None):
    if payload.transposed:
        raise ValueError("grouped requantization takes a rows-orientation payload")
    out = _extension().requantize(payload.data, payload.scales, payload.tensor_scale, list(payload.rows), kt16,
                                  _host(dithers, units), RULE_IDS[rule], constant, units)
    return _payload(out, payload.rows, payload.cols, True)


def forward(matrices, *, rule, splits=None):
    device = matrices.device if splits is not None else matrices[0].device
    count = len(splits) if splits is not None else len(matrices)
    return single(matrices, identity(device), [0.0] * count, rule=rule, constant=1.0, transposed=False, splits=splits)


_SEG_NEW = object.__new__
_SEG_SET = object.__setattr__
_EXT_CACHE = (None, None, None, None, None)
_IDENTITY_CACHE = {}


def _make_segment(data, scales, tensor_scale, original_shape, padded_shape, amax, transposed):
    p = _SEG_NEW(SegmentPayload)
    _SEG_SET(p, "__dict__", {
        "data": data, "scales": scales, "tensor_scale": tensor_scale,
        "original_shape": original_shape, "padded_shape": padded_shape,
        "amax": amax, "transposed": transposed,
    })
    return p


def _dense_fns():
    global _EXT_CACHE
    ext = _extension()
    if ext is not _EXT_CACHE[0]:
        _EXT_CACHE = (
            ext,
            getattr(ext, "dense_pair", None),
            getattr(ext, "dense_single", None),
            getattr(ext, "dense_requantize", None),
            getattr(ext, "dense_storage", None),
        )
    return _EXT_CACHE


def dense_pair(matrix, kt, dithers, *, rule, constant, units=None):
    """Raw dY (contiguous BF16 matrix) in both backward orientations from one read."""
    rows, cols = matrix.shape
    ext, fn, _, _, _ = _dense_fns()
    if fn is not None:
        if units is not None:
            d0 = d1 = 0.0
        else:
            d0, d1 = dithers
        c0, s0, t0, a0, c1, s1, t1, a1 = fn(matrix, kt, d0, d1, RULE_IDS[rule], constant, units)
        pr, pc = (rows + 127) & -128, (cols + 127) & -128
        return (_make_segment(c0, s0, t0, (rows, cols), (pr, pc), a0, False),
                _make_segment(c1, s1, t1, (cols, rows), (pc, pr), a1, True))
    d0, d1 = ([], []) if units is not None else ([dithers[0]], [dithers[1]])
    out = ext.pair([matrix], [], kt, d0, d1, RULE_IDS[rule], constant,
                   None if units is None else units.view(2, 1, 3))
    return _segment(out[:4], rows, cols, False), _segment(out[4:], rows, cols, True)


def dense_single(matrix, kt, dither, *, rule, constant, transposed, units=None):
    """One orientation of one contiguous BF16 matrix."""
    rows, cols = matrix.shape
    ext, _, fn, _, _ = _dense_fns()
    if fn is not None:
        t_flag = bool(transposed)
        c, s, t, a = fn(matrix, kt, 0.0 if units is not None else dither, RULE_IDS[rule], constant, t_flag, units)
        pr, pc = (rows + 127) & -128, (cols + 127) & -128
        if t_flag:
            return _make_segment(c, s, t, (cols, rows), (pc, pr), a, True)
        return _make_segment(c, s, t, (rows, cols), (pr, pc), a, False)
    return _segment(ext.single([matrix], [], kt, [] if units is not None else [dither], RULE_IDS[rule],
                               constant, bool(transposed), None if units is None else units.view(1, 3)),
                    rows, cols, bool(transposed))


def dense_forward(matrix, *, rule):
    """Deterministic forward encoder of one contiguous BF16 matrix."""
    dev = matrix.device
    kt = _IDENTITY_CACHE.get(dev)
    if kt is None:
        kt = _IDENTITY_CACHE[dev] = identity(dev)
    return dense_single(matrix, kt, 0.0, rule=rule, constant=1.0, transposed=False)


def dense_requantize(payload, kt16, dither, *, rule, constant, units=None):
    """Decode, transpose, rotate and encode a rows-orientation NativePayload."""
    rows, cols = payload.original_shape
    ext, _, _, fn, _ = _dense_fns()
    if fn is not None:
        c, s, t, a = fn(payload.data, payload.scales, payload.tensor_scale, rows, kt16,
                        0.0 if units is not None else dither, RULE_IDS[rule], constant, units)
        pr, pc = (rows + 127) & -128, (cols + 127) & -128
        return _make_segment(c, s, t, (cols, rows), (pc, pr), a, True)
    scale = payload.tensor_scale if payload.tensor_scale.dim() == 1 else payload.tensor_scale.reshape(1)
    out = ext.requantize(payload.data, payload.scales, scale, [rows], kt16,
                         [] if units is not None else [dither], RULE_IDS[rule], constant,
                         None if units is None else units.view(1, 3))
    return _segment(out, rows, cols, True)


def dense_storage(cls, fields, payload):
    """Construct TE's NVFP4TensorStorage of a SegmentPayload in C++."""
    ext, _, _, _, fn = _dense_fns()
    if fn is not None:
        if payload.transposed:
            cols, rows = payload.original_shape
            return fn(cls, fields, payload.data, payload.scales, payload.amax, rows, cols, True)
        rows, cols = payload.original_shape
        return fn(cls, fields, payload.data, payload.scales, payload.amax, rows, cols, False)
    operand = (payload.data, payload.scales, payload.amax, payload.transposed)
    if payload.transposed:
        cols, rows = payload.original_shape
        return ext.storages(cls, fields, None, operand, [rows], cols)[0]
    rows, cols = payload.original_shape
    return ext.storages(cls, fields, operand, None, [rows], cols)[0]


def storages(cls, fields, rowwise=None, columnwise=None):
    reference = rowwise if rowwise is not None else columnwise
    return _extension().storages(cls, fields, None if rowwise is None else rowwise.operand(),
                                 None if columnwise is None else columnwise.operand(), list(reference.rows),
                                 reference.cols)
