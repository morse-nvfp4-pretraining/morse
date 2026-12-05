"""Unit tests for the core Morse encoder reference math and bug-fix regressions."""
from __future__ import annotations

import math
import pytest
import torch

from morse_nvfp4 import morse
from morse_nvfp4.quartet2_native import decode


def test_haar_and_rotations_orthogonality():
    g = torch.Generator().manual_seed(42)
    q128 = morse.haar(2, "cpu", g, size=128)
    assert q128.shape == (2, 128, 128)
    eye = torch.eye(128)
    for m in q128:
        assert torch.allclose(m @ m.T, eye, atol=1e-5)
        assert torch.allclose(m.T @ m, eye, atol=1e-5)

    r64 = morse.rotations(2, "cpu", g, block=64)
    assert r64.shape == (2, 128, 128)
    for m in r64:
        assert torch.allclose(m @ m.T, eye, atol=1e-5)
        assert float(m[:64, 64:].abs().max()) == 0.0
        assert float(m[64:, :64].abs().max()) == 0.0


def test_rules_ordering_and_zero_preservation():
    g = torch.Generator().manual_seed(7)
    y = torch.randn(512, 128, generator=g)
    u = torch.rand(512, generator=g)
    mses = {}
    for rule in morse.RULES:
        q = morse.dequantize_rows(y, u, rule)
        assert q.shape == y.shape
        assert torch.isfinite(q).all()
        mses[rule] = float((q - y).square().mean())
    assert mses["4d"] < mses["2d"] < mses["1d"]

    zeros = torch.zeros(4, 128)
    for rule in morse.RULES:
        q = morse.dequantize_rows(zeros, torch.rand(4, generator=g), rule)
        assert torch.equal(q, zeros)


def test_shift_tiny_tensor_no_nan_regression():
    """Regression: shift() must clamp exponent to [-126, 126] so tiny values never produce 0 * inf = NaN."""
    for value in (0.0, 1e-44, 1e-40, 1e-38, 1e-20, 1.0, 1e20, 1e35):
        maximum = torch.tensor(value, dtype=torch.float32)
        k = morse.shift(maximum)
        assert -126 <= int(k) <= 126
        scaled = (maximum * torch.exp2(-k.float())).to(torch.float8_e4m3fn).float()
        assert torch.isfinite(scaled).all(), f"non-finite E4M3 scale for value={value}"
        if value == 0.0:
            assert int(k) == 0

    # End-to-end encode() on tiny tensors must never emit NaN scale bytes or NaN decodes.
    tiny = torch.full((128, 128), 1e-40, dtype=torch.float32)
    payload = morse.encode(tiny, 0.25, rule="4d", constant=1.0, original_shape=(128, 128))
    decoded = decode(payload)
    assert torch.isfinite(decoded).all()
    assert torch.isfinite(payload.tensor_scale).all()


def test_steps_near_flt_max_no_overflow_regression():
    """Regression: _steps() must clamp stepped E4M3 codes to [0, 2039] without overflowing to Inf/NaN."""
    huge = torch.tensor([1e38, 3.0e38, 3.3e38], dtype=torch.float32)
    for offset in (-2, -1, 0, 1, 4, 5, 16):
        out = morse._steps(huge, offset)
        assert torch.isfinite(out).all(), f"_steps overflowed for offset={offset}: {out}"
    tiny = torch.tensor([0.0, 1e-38, 1e-37], dtype=torch.float32)
    for offset in (-8, -1, 0, 1, 5):
        out = morse._steps(tiny, offset)
        assert torch.isfinite(out).all()


def test_scale_shift_invariance_of_gain():
    g = torch.Generator().manual_seed(123)
    base = torch.randn(4096, 128, generator=g)
    u = torch.rand(4096, generator=g)
    gains = []
    for factor in (1.0, 1.37, 1.83, 1.29 * 2.0 ** -10, 1.71 * 2.0 ** 10):
        y = base * factor
        q = morse.dequantize_rows(y, u, "4d")
        gain = float((y * q).double().sum() / y.double().square().sum())
        gains.append(gain)
    # Every rescaled gain should sit tightly around the calibrated constant for 4d.
    for gain in gains:
        assert abs(gain / morse.CONSTANTS["4d"] - 1.0) < 2e-3
    assert max(gains) - min(gains) < 1e-3


def test_encode_matrix_roundtrip_matches_dequantize_rows():
    g = torch.Generator().manual_seed(99)
    matrix = torch.randn(128, 128, generator=g)
    payload = morse.encode(matrix, 0.0, rule="4d", constant=1.0, original_shape=(128, 128))
    decoded = decode(payload)
    assert decoded.shape == (128, 128)
    assert torch.isfinite(decoded).all()
    ref = morse.dequantize_rows(matrix, torch.zeros(128), "4d")
    assert torch.allclose(decoded, ref, atol=1e-5, rtol=1e-5)


def test_morse_runtime_scoping():
    assert morse._active is False
    with morse.morse_runtime(rule="4d", block=64):
        assert morse._active is True
    assert morse._active is False
    with pytest.raises(ValueError):
        with morse.morse_runtime(rule="invalid"):
            pass
    assert morse._active is False
