"""Morse NVFP4 encoders (Mean-corrected, Orthogonally Rotated, Scale-shifted Encoding):
Haar rotation, scale dither, fixed 1/c bias correction, and deterministic forward rules.

Each linear backward shares one Haar-random orthogonal 128x128 rotation (two independent Haar(64) blocks on the
diagonal: QR of Gaussian matrices with positive-diagonal R, rounded to BF16 for the tensor-core product) across its
four backward encodes. Each encode draws one dither U ~ Uniform[0, 1): the scale shift 2**U of the name. Group scales
are 3-mantissa-bit roundings of amax / (L * 2**U) with an unbounded exponent. Morse-nd picks among n candidate group
scales:
  - 1d: nearest amax/6
  - 2d: lower squared reconstruction error of amax/6 and amax/4 (Four Over Six's choice, six on ties)
  - 4d: lowest squared reconstruction error among E4M3 grid steps (-1, 0, +4, +5) from nearest amax/6
A power of two 2**k fits the largest chosen scale into E4M3, and the decode scale is e4m3 * 2**(k + U) / c. Over the
rotation and dither every block's mean decode is c times the block (Haar equivariance plus period-one scale
invariance), so dividing by the calibrated constant c makes the encoder unbiased; given the draws it is deterministic.

The forward encoder uses the same rule without rotation or dither (U = 0, c = 1). Torch functions here are the exact
mathematical reference; CUDA training uses the fused Blackwell tcgen05 kernels (morse_grouped_cuda). Importing this
module neither imports torch nor initializes CUDA.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext

from . import quartet2_native
from .quartet2_native import NativePayload, Rotation, padded_shape, saved_forward_bf16

ALGORITHM_ID = "morse-v2"
BLOCK, GROUP = 128, 16
RULES = ("1d", "2d", "4d")
# E4M3 grid steps from the nearest amax/6 scale (consecutive 3-bit-mantissa bit patterns).
OFFSETS_4D = (-1, 0, 4, 5)
# Calibrated c = E<y, Q(y)> / E||y||^2 on 2**25 dithered Gaussian blocks.
CONSTANTS = {"1d": .9954740844589433, "2d": .9966345677880483, "4d": .991114841504787}
POOL = 1024
ROTATION_BLOCK = 64
CHUNK = 1 << 24
# "tcgen05": fused Blackwell kernels on CUDA; "torch": PyTorch reference (also used on CPU).
IMPLEMENTATION = "tcgen05"

_active = False


def settings(rule="4d", block=None):
    block = block or ROTATION_BLOCK
    return {"algorithm": ALGORITHM_ID, "rule": rule, "constant": CONSTANTS[rule], "block": BLOCK, "group": GROUP,
            "rotation_block": block,
            "rotation": (f"fresh Haar O({block}) blocks per linear backward (Gaussian QR, positive diag R, FP64 Cholesky-QR2), "
                         "BF16, shared by all four encodes and every 128 window"),
            "dither": "U = parent CPU seed / 2**32 per encode; unit 2**U",
            "group_scale": _rule_text(rule),
            "codes": "E2M1 round-to-nearest, saturating (ties away from zero in the tcgen05 kernels, even in the reference)",
            "tensor_scale": "2**(k+U)/c; smallest k with max chosen scale * 2**-k <= 448",
            "implementation": IMPLEMENTATION, "pool": POOL,
            "seed": "one parent CPU seed draw per encode (the dither); rotations from the default CUDA generator",
            "saved_operands": "native payloads requantized; BF16 operands (BF16 forward) encoded directly, transposed",
            "gemms": "unchanged native TE"}


def forward_settings(rule="4d"):
    return {"algorithm": ALGORITHM_ID, "rule": rule, "group": GROUP, "group_scale": _rule_text(rule),
            "rotation": "none", "dither": "none (U = 0)", "constant": 1.0,
            "codes": "E2M1 round-to-nearest, saturating (ties away from zero in the tcgen05 kernels, even in the reference)",
            "tensor_scale": "2**k; smallest k with max chosen scale * 2**-k <= 448", "implementation": IMPLEMENTATION}


def _rule_text(rule):
    return {"1d": "nearest E4M3 of amax/6", "2d": "lower SSE of amax/6 and amax/4 (Four Over Six's choice, six on ties)",
            "4d": f"lowest SSE of E4M3 steps {OFFSETS_4D} from nearest amax/6 (earlier step on ties)"}[rule]


def _scope(device):
    import torch
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def _fused(device):
    return IMPLEMENTATION == "tcgen05" and device.type == "cuda"


def haar(count, device, generator=None, size=BLOCK):
    """Haar-distributed orthogonal size x size matrices in FP32: Q of G = QR with positive diag(R), G Gaussian.

    Two FP64 Cholesky-QR passes compute Q without host synchronization. Conditioning depends only on R, which is
    independent of Q for Gaussian G, so keeping the first count well-conditioned draws preserves exact Haar measure.
    """
    import torch
    draws = count + count // 16 + 4
    q = torch.randn((draws, size, size), dtype=torch.float64, device=device, generator=generator)
    good = torch.ones(draws, dtype=torch.bool, device=device)
    for _ in range(2):
        r, info = torch.linalg.cholesky_ex(q.mT @ q, upper=True)
        good &= info == 0
        q = torch.linalg.solve_triangular(torch.where(good[:, None, None], r, torch.eye(size, dtype=r.dtype, device=device)),
                                          q, upper=True, left=False)
    good &= q.isfinite().all(-1).all(-1)
    torch._assert_async(good.sum() >= count, "too few well-conditioned Haar draws")
    first = torch.argsort((~good).to(torch.uint8), stable=True)[:count]
    return q[first].float()


def rotations(count, device, generator=None, block=None):
    """Return ``count`` 128x128 rotations: one Haar(128) or two independent Haar(64) blocks on the diagonal."""
    import torch
    block = block or ROTATION_BLOCK
    if block == BLOCK:
        return haar(count, device, generator)
    if block != 64:
        raise ValueError("rotation blocks are 64 or 128 wide")
    result = torch.zeros((count, BLOCK, BLOCK), device=device)
    pieces = haar(2 * count, device, generator, size=64).reshape(count, 2, 64, 64)
    result[:, :64, :64], result[:, 64:, 64:] = pieces[:, 0], pieces[:, 1]
    return result


def rotate(matrix, transform):
    """Multiply every 128-wide row block of a padded matrix by transform in FP32 (stored = block @ transform)."""
    import torch
    rows, cols = matrix.shape
    if rows % BLOCK or cols % BLOCK:
        raise ValueError("rotation needs a padded matrix")
    transform = transform.float()
    result = torch.empty((rows, cols), dtype=torch.float32, device=matrix.device)
    step = max(1, CHUNK // cols)
    for start in range(0, rows, step):
        part = matrix[start:start + step].float()
        result[start:start + step] = (part.reshape(-1, BLOCK) @ transform).reshape(part.shape)
    return result


def _round_m3(value):
    """Non-negative FP32 rounded to 3 mantissa bits, nearest-even, with FP32's exponent range."""
    import torch
    bits = value.contiguous().view(torch.int32)
    return ((bits + (0x7FFFF + ((bits >> 20) & 1))) & -(1 << 20)).view(torch.float32)


def _steps(scale, offset):
    """Move 3-mantissa-bit scales by E4M3 grid steps (consecutive bit patterns); zero stays zero."""
    import torch
    index = scale.contiguous().view(torch.int32) >> 20
    # Clamp to [0, 2039] (max finite 3-mantissa-bit FP32 has biased exponent 254, mantissa 7 -> 254*8+7 = 2039).
    return torch.where(index > 0, (index + offset).clamp(0, 2039) << 20, 0).int().view(torch.float32)


def quantize(rotated, base, inv_base, rule):
    """Codes and unbounded 3-bit-mantissa scales per 16-group, in units of base = 2**U (scalar or per row)."""
    import torch
    from .quartet2_backward import _codes_rne, _values
    rows, cols = rotated.shape
    groups = rotated.reshape(rows, cols // GROUP, GROUP)
    unit = groups.abs().amax(-1) * inv_base
    sixth = torch.tensor(1 / 6, dtype=torch.float32).item()
    if rule == "1d":
        candidates = [_round_m3(unit * sixth)]
    elif rule == "2d":
        candidates = [_round_m3(unit * sixth), _round_m3(unit * .25)]
    elif rule == "4d":
        nearest = _round_m3(unit * sixth)
        candidates = [_steps(nearest, offset) for offset in OFFSETS_4D]
    else:
        raise ValueError("unknown Morse rule")
    best = None
    for scale in candidates:
        step = scale * base
        codes = _codes_rne(groups * torch.where(step > 0, torch.reciprocal(step), 0)[..., None])
        error = (groups - _values(codes) * step[..., None]).square().sum(-1)
        if best is None:
            best = [codes, scale, error]
        else:
            better = error < best[2]
            best = [torch.where(better[..., None], codes, best[0]), torch.where(better, scale, best[1]),
                    torch.where(better, error, best[2])]
    return best[0].reshape(rows, cols), best[1]


def dequantize_rows(rotated, dither, rule):
    """Decode (before 1/c) of each row as its own tensor with its own dither, at unbounded scale range."""
    import torch
    from .quartet2_backward import _values
    base, inv_base = torch.exp2(dither.float())[:, None], torch.exp2(-dither.float())[:, None]
    codes, scale = quantize(rotated, base, inv_base, rule)
    return _values(codes) * (scale * base).repeat_interleave(GROUP, dim=1)


def shift(maximum):
    """Integer k in [-126, 126] with maximum * 2**-k <= 448 (largest E4M3), from exact float bits; 0 for zero."""
    import torch
    bits = maximum.contiguous().view(torch.int32)
    k = (((bits >> 23) & 255) - 135 + (((bits >> 20) & 7) == 7).int()).clamp(-126, 126)
    return torch.where(maximum > 0, k, 0)


def encode(rotated, dither, *, rule, constant, original_shape):
    """Packed native payload of rotated FP32 values with one dither for the whole tensor."""
    import torch
    rows, cols = rotated.shape
    base = 2.0 ** dither
    data = torch.empty((rows, cols // 2), dtype=torch.uint8, device=rotated.device)
    scales = torch.empty((rows, cols // GROUP), dtype=torch.float32, device=rotated.device)
    step = max(1, CHUNK // cols)
    for start in range(0, rows, step):
        codes, scale = quantize(rotated[start:start + step], base, 2.0 ** -dither, rule)
        data[start:start + step] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[start:start + step] = scale
    k = shift(scales.max())
    e4m3 = (scales * torch.exp2(-k.float())).to(torch.float8_e4m3fn)
    swizzled = (e4m3.view(torch.uint8).reshape(rows // 128, 128, cols // 64, 4).permute(0, 2, 1, 3)
                .reshape(-1, 4, 32, 4).permute(0, 2, 1, 3).contiguous()
                .reshape(rows, cols // GROUP).view(torch.float8_e4m3fn))
    unit = torch.tensor(base / constant, dtype=torch.float32, device=rotated.device)
    return NativePayload(data, swizzled, (unit * torch.exp2(k.float())).reshape(()).contiguous(),
                         tuple(original_shape), (rows, cols))


def _dither(backend, seed):
    return backend._seed(seed) / 2.0 ** 32


def _matrix(value):
    if value.ndim != 2 or value.shape[1] % 8:
        raise ValueError("the Morse kernels need a matrix with columns divisible by 8")
    return value if value.is_contiguous() else value.contiguous()


def _kernels(backend, implementation):
    return (implementation or IMPLEMENTATION) == "tcgen05" and backend.device.type == "cuda"


def quantize_gradient(backend, value, rotation, *, transpose=False, seed=None, rule="4d", runtime=None,
                      implementation=None):
    """Morse replacement for the raw-dY encoder in either backward orientation.

    On Blackwell CUDA, the rows call (no explicit seed) draws both dithers, encodes both orientations from a single
    global-memory read, and caches the transposed payload for the immediately following transposed call.
    """
    if runtime is not None:
        runtime.calls["raw_dy_true" if transpose else "raw_dy_false"] += 1
    if _kernels(backend, implementation):
        from . import morse_grouped_cuda as fused
        key = (value.data_ptr(), value.shape, value.stride(), value._version)
        pending = getattr(rotation, "pending_transposed", None)
        rotation.pending_transposed = None
        if transpose and seed is None and pending is not None and pending[0] == key:
            return pending[1]
        matrix, constant = _matrix(value), CONSTANTS[rule]
        units = getattr(rotation, "units", None)
        if units is not None and (transpose or seed is not None):
            raise RuntimeError("device-RNG Morse encodes raw dY as one pair")
        if not transpose and seed is None:
            if units is not None:
                rows, columns = fused.dense_pair(matrix, rotation.kt, None, rule=rule, constant=constant,
                                                 units=units[:2])
            else:
                dithers = (_dither(backend, None), _dither(backend, None))
                rows, columns = fused.dense_pair(matrix, rotation.kt, dithers, rule=rule, constant=constant)
            rotation.pending_transposed = (key, columns)
            return rows
        return fused.dense_single(matrix, rotation.kt, _dither(backend, seed), rule=rule,
                                  constant=constant, transposed=transpose)
    import torch
    with _scope(backend.device), torch.no_grad():
        matrix, original = backend._matrix(value)
        dither = _dither(backend, seed)
        if transpose:
            matrix, original = matrix.T, tuple(reversed(original))
        return encode(rotate(matrix, rotation.h), dither, rule=rule,
                      constant=CONSTANTS[rule], original_shape=original)


def quantize_saved(backend, value, rotation, *, seed=None, rule="4d", runtime=None, implementation=None):
    """Morse encoding of a BF16 saved operand (W for Dgrad, X for Wgrad) in its transposed backward orientation."""
    if runtime is not None:
        runtime.calls["saved_bf16"] += 1
    if getattr(rotation, "units", None) is not None:
        raise RuntimeError("device-RNG Morse requantizes Morse forward payloads only")
    dither = _dither(backend, seed)
    if _kernels(backend, implementation):
        from . import morse_grouped_cuda as fused
        return fused.dense_single(_matrix(value), rotation.kt, dither, rule=rule,
                                  constant=CONSTANTS[rule], transposed=True)
    import torch
    with _scope(backend.device), torch.no_grad():
        matrix, original = backend._matrix(value)
        return encode(rotate(matrix.T, rotation.h), dither, rule=rule,
                      constant=CONSTANTS[rule], original_shape=tuple(reversed(original)))


def requantize(backend, payload, rotation, *, seed=None, rule="4d", runtime=None, implementation=None):
    """Morse replacement for saved forward X/W payloads: decode, transpose, rotate, and encode."""
    import torch
    from .morse_grouped_cuda import SegmentPayload
    if not isinstance(payload, SegmentPayload):
        if not isinstance(payload, NativePayload):
            raise ValueError("Morse requantization requires a saved NativePayload")
        rows, cols = payload.padded_shape
        if (padded_shape(payload.original_shape) != (rows, cols)
                or tuple(payload.data.shape) != (rows, cols // 2) or payload.data.dtype != torch.uint8
                or tuple(payload.scales.shape) != (rows, cols // 16)
                or payload.scales.dtype != torch.float8_e4m3fn
                or payload.tensor_scale.dtype != torch.float32 or payload.tensor_scale.numel() != 1
                or any(t.device != backend.device or not t.is_contiguous()
                       for t in (payload.data, payload.scales, payload.tensor_scale))):
            raise ValueError("Invalid saved packed NVFP4 forward payload")
    if runtime is not None:
        runtime.calls["saved"] += 1
    units = getattr(rotation, "units", None)
    if units is not None:
        row = rotation.saved_units
        if seed is not None or row > 3 or not _kernels(backend, implementation):
            raise RuntimeError("device-RNG Morse requantizes two saved operands per backward on the fused kernels")
        from . import morse_grouped_cuda as fused
        rotation.saved_units = row + 1
        return fused.dense_requantize(payload, rotation.kt16, None, rule=rule, constant=CONSTANTS[rule],
                                      units=units[row])
    dither = _dither(backend, seed)
    if _kernels(backend, implementation):
        from . import morse_grouped_cuda as fused
        return fused.dense_requantize(payload, rotation.kt16, dither, rule=rule, constant=CONSTANTS[rule])
    with _scope(backend.device), torch.no_grad():
        return encode(rotate(saved_forward_bf16(payload).T, rotation.h), dither,
                      rule=rule, constant=CONSTANTS[rule], original_shape=tuple(reversed(payload.original_shape)))


def forward(backend, value, *, rule="4d", implementation=None):
    """Deterministic forward encoder: the rule alone (no rotation, U = 0, c = 1), groups along K."""
    if _kernels(backend, implementation):
        from . import morse_grouped_cuda as fused
        return fused.dense_forward(_matrix(value), rule=rule)
    import torch
    with _scope(backend.device), torch.no_grad():
        matrix, original = backend._matrix(value)
        return encode(matrix.float(), 0.0, rule=rule, constant=1.0, original_shape=original)


class DeviceDraws:
    """Graph-safe pre-drawn rotations and dithers for CUDA-graph replays."""

    def __init__(self, device, demand, spare, constant, block):
        import torch
        self.device, self.demand, self.size = device, demand, demand + spare
        self.constant, self.block = constant, block
        matrix = BLOCK * BLOCK * 2
        self.slot_bytes = 2 * matrix + 4 * 3 * 4
        self.pool = torch.empty((self.size, self.slot_bytes), dtype=torch.uint8, device=device)
        self.slot = torch.empty((1, self.slot_bytes), dtype=torch.uint8, device=device)
        self.counter = torch.zeros(1, dtype=torch.int64, device=device)
        self.kt = self.slot[0, :matrix].view(torch.bfloat16).view(BLOCK, BLOCK)
        self.kt16 = self.slot[0, matrix:2 * matrix].view(torch.float16).view(BLOCK, BLOCK)
        self.units = self.slot[0, 2 * matrix:].view(torch.float32).view(4, 3)
        self.draws = 0

    def _fields(self, tensor, rows):
        import torch
        matrix = BLOCK * BLOCK * 2
        return (tensor[:, :matrix].view(torch.bfloat16).view(rows, BLOCK, BLOCK),
                tensor[:, matrix:2 * matrix].view(torch.float16).view(rows, BLOCK, BLOCK),
                tensor[:, 2 * matrix:].view(torch.float32).view(rows, 4, 3))

    def draw(self):
        import torch
        from .morse_grouped_cuda import units
        with torch.no_grad():
            kt, kt16, values = self._fields(self.pool, self.size)
            for start in range(0, self.size, POOL):
                stop = min(start + POOL, self.size)
                drawn = rotations(stop - start, self.device, block=self.block).bfloat16().transpose(-1, -2)
                kt[start:stop].copy_(drawn)
                kt16[start:stop].copy_(drawn.half())
            dithers = torch.randint(0, 2**32, (self.size, 4), dtype=torch.int64, device=self.device).double() / 2.0**32
            values.copy_(units(dithers, self.constant))
            self.counter.zero_()
        self.draws += 1

    def take(self):
        import torch
        torch.index_select(self.pool, 0, self.counter, out=self.slot)
        self.counter.add_(1)

    def taken(self):
        return int(self.counter.item())


class MorseRuntime:
    def __init__(self, rule="4d", block=None):
        if rule not in RULES or CONSTANTS[rule] is None:
            raise ValueError("Morse rule needs a calibrated constant")
        self.rule, self.block = rule, block or ROTATION_BLOCK
        if self.block != 64 and IMPLEMENTATION == "tcgen05":
            raise ValueError("the fused kernels use two 64-wide Haar blocks per 128 window")
        self.pool, self.left = None, 0
        self.device_draws = None
        self.reset_counts()

    def enable_device_rng(self, device, demand, spare):
        if IMPLEMENTATION != "tcgen05" or self.device_draws is not None or self.pool is not None:
            raise RuntimeError("device-RNG Morse needs the fused kernels, enabled once before any draw")
        self.device_draws = DeviceDraws(device, demand, spare, CONSTANTS[self.rule], self.block)

    def device_settings(self):
        return {"dither": "U = k / 2**32 per encode, k uniform uint32 from the default CUDA generator, drawn per update",
                "seed": "default CUDA generator: one device pool per update (rotations and dithers), one slot per linear backward",
                "pool": f"{self.device_draws.size} slots per update ({self.device_draws.demand} taken by its backwards)"}

    def reset_counts(self):
        self.calls = {"raw_dy_false": 0, "raw_dy_true": 0, "saved": 0, "saved_bf16": 0}
        self.rotations = 0

    def rotation(self, device):
        import torch
        if self.device_draws is not None:
            draws = self.device_draws
            draws.take()
            self.rotations += 1
            rotation = Rotation(draws.kt.mT)
            rotation.kt, rotation.kt16, rotation.units = draws.kt, draws.kt16, draws.units
            rotation.saved_units = 2
            return rotation
        if not self.left:
            import torch
            with torch.no_grad():
                h = rotations(POOL, device, block=self.block).bfloat16()
                kt = h.transpose(-1, -2).contiguous()
                kt16 = kt.half()
                self.pool, self.left = (h.unbind(0), kt.unbind(0), kt16.unbind(0)), POOL
        self.rotations += 1
        idx = self.left - 1
        self.left = idx
        hs, kts, kt16s = self.pool
        rotation = Rotation(hs[idx])
        rotation.kt, rotation.kt16 = kts[idx], kt16s[idx]
        return rotation

    def evidence(self):
        result = {**settings(self.rule, self.block), "calls": dict(self.calls), "rotations": self.rotations}
        if self.device_draws is not None:
            result.update(self.device_settings(), device_rng={
                "pool_slots": self.device_draws.size, "demand_per_update": self.device_draws.demand,
                "pool_draws": self.device_draws.draws})
        return result


@contextmanager
def morse_runtime(*, rule="4d", block=None):
    """Replace the rotation and every backward encoder of Quartet2NativeBackend for one process scope."""
    global _active
    if _active:
        raise RuntimeError("only one Morse backward runtime can be active")
    cls = quartet2_native.Quartet2NativeBackend
    originals = cls.rotate, cls.quantize_gradient, cls.quantize_saved, cls.requantize
    runtime = MorseRuntime(rule, block)

    def rotation(backend, *, signs=None):
        if signs is not None:
            raise ValueError("Morse rotations are Haar draws, not sign vectors")
        return runtime.rotation(backend.device)

    def gradient(backend, value, rotation, *, transpose=False, seed=None):
        return quantize_gradient(backend, value, rotation, transpose=transpose, seed=seed, rule=rule, runtime=runtime)

    def saved_bf16(backend, value, rotation, *, seed=None):
        return quantize_saved(backend, value, rotation, seed=seed, rule=rule, runtime=runtime)

    def saved(backend, payload, rotation, *, seed=None):
        return requantize(backend, payload, rotation, seed=seed, rule=rule, runtime=runtime)

    _active = True
    try:
        cls.rotate, cls.quantize_gradient, cls.quantize_saved, cls.requantize = rotation, gradient, saved_bf16, saved
        yield runtime
    finally:
        cls.rotate, cls.quantize_gradient, cls.quantize_saved, cls.requantize = originals
        _active = False
