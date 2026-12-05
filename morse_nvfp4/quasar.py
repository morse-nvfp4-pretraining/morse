"""QUASAR 1x16 row-wise weight fitting (Triton fused search + PyTorch eager reference)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import torch
from torch import Tensor

FACTORS = (.7, .8, .9, 1., .75, .85, .95, 1.05, 1.1)
RECIPES = ("factored", "muon_update", "factored_shrink")


def recipe_options(recipe):
    if recipe not in RECIPES:
        raise ValueError(f"unknown QUASAR recipe: {recipe!r}")
    return FACTORS, 1, .1 if recipe == "factored_shrink" else 0.


def validate_search_options(factors=FACTORS, refine_iterations=1, shrinkage=0.):
    if (not isinstance(factors, tuple) or not factors or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0 for value in factors)
            or len(set(factors)) != len(factors)):
        raise ValueError("QUASAR factors must be distinct finite positive numbers in a tuple")
    if type(refine_iterations) is not int or not 0 <= refine_iterations <= 1:
        raise ValueError("QUASAR refinement iterations must be zero or one")
    if (isinstance(shrinkage, bool) or not isinstance(shrinkage, (int, float))
            or not math.isfinite(shrinkage) or not 0 <= shrinkage <= 1):
        raise ValueError("QUASAR shrinkage must be finite and between zero and one")
    return tuple(float(value) for value in factors), refine_iterations, float(shrinkage)


_VALUES = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)


def encode_e2m1(value: Tensor) -> Tensor:
    """Saturating E2M1 round-to-nearest-even, preserving signed zero."""
    boundaries = value.new_tensor((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.))
    magnitude = value.abs().contiguous()
    code = torch.bucketize(magnitude, boundaries)
    tie_up = (code % 2 == 1) & (magnitude == boundaries[code.clamp_max(6)])
    return (code + tie_up + 8 * torch.signbit(value)).to(torch.uint8)


def decode_e2m1(codes: Tensor) -> Tensor:
    return torch.tensor(_VALUES, dtype=torch.float32, device=codes.device)[codes.long()]


def _fp8(scale: Tensor) -> Tensor:
    return scale.clamp(0, 448).to(torch.float8_e4m3fn).float()


@dataclass
class Row16Reconstruction:
    codes: Tensor
    scales: Tensor
    tensor_scale: Tensor
    factors: Tensor

    def dequantize(self):
        return decode_e2m1(self.codes) * (self.tensor_scale * self.scales).repeat_interleave(16, -1)


@torch.no_grad()
def search_row16(weight, saliency=None, *, tensor_scale=None, stock_codes=None,
                 stock_scales=None, factors=FACTORS, refine_iterations=1, shrinkage=0.):
    """Eager reference oracle for 1x16 row-wise QUASAR weight fitting."""
    factors, refine_iterations, shrinkage = validate_search_options(factors, refine_iterations, shrinkage)
    if (weight.ndim != 2 or not weight.is_floating_point() or not weight.numel()
            or weight.shape[1] % 16 or not bool(weight.isfinite().all())):
        raise ValueError("row16 weight must be a finite matrix with columns divisible by 16")
    w = weight.detach().float().reshape(weight.shape[0], -1, 16)
    if saliency is None:
        h = torch.ones_like(w)
    else:
        if (saliency.shape != weight.shape or saliency.device != weight.device
                or not bool(saliency.isfinite().all()) or bool((saliency < 0).any())):
            raise ValueError("row16 saliency must be matching finite nonnegative values")
        h = saliency.detach().float().reshape_as(w)
        maximum = h.amax(-1, keepdim=True)
        h = torch.where(maximum > 0, h / torch.where(maximum > 0, maximum, 1.), 1.)
    if shrinkage:
        mean = h.sum(-1, keepdim=True) / 16
        h = (1. - shrinkage) * h + shrinkage * mean
    maximum = w.abs().amax(-1)
    if tensor_scale is None:
        tensor_scale = (maximum.max() / 2688).clamp_min(torch.finfo(torch.float32).tiny)
    a = torch.as_tensor(tensor_scale, device=weight.device, dtype=torch.float32).detach()
    if a.numel() != 1 or not bool(a.isfinite().all()) or not bool(a > 0):
        raise ValueError("row16 tensor_scale must be one finite positive FP32 value")
    a = a.reshape(())
    norm = torch.where(maximum > 0, maximum, 1.)
    normalized = w / norm[..., None]
    if (stock_codes is None) != (stock_scales is None):
        raise ValueError("stock codes and scales must be supplied together")
    if stock_codes is None:
        best_scale = _fp8((maximum / 6) / a)
        effective = a * best_scale
        best_codes = encode_e2m1(w / torch.where(effective > 0, effective, 1.)[..., None])
    else:
        best_scale = stock_scales.detach().float()
        best_codes = stock_codes.detach().reshape_as(w)

    def error(codes, scales):
        residual = decode_e2m1(codes) * (a * scales)[..., None] / norm[..., None] - normalized
        return (h * residual.square()).sum(-1)

    best_error = error(best_codes, best_scale)
    chosen_factors = torch.zeros_like(maximum)
    for factor in factors:
        codes = encode_e2m1(normalized * (6 / factor))
        q = decode_e2m1(codes)
        numerator = (h * q * normalized).sum(-1)
        denominator = (h * q.square()).sum(-1)
        fitted = numerator / torch.where(denominator > 0, denominator, 1.) * norm
        scale = _fp8(fitted / a)
        candidate_error = error(codes, scale)
        improve = candidate_error < best_error
        best_codes = torch.where(improve[..., None], codes, best_codes)
        best_scale = torch.where(improve, scale, best_scale)
        best_error = torch.where(improve, candidate_error, best_error)
        chosen_factors = torch.where(improve, factor, chosen_factors)
    for _ in range(refine_iterations):
        effective = a * best_scale
        codes = encode_e2m1(w / torch.where(effective > 0, effective, 1.)[..., None])
        q = decode_e2m1(codes)
        numerator = (h * q * normalized).sum(-1)
        denominator = (h * q.square()).sum(-1)
        fitted = numerator / torch.where(denominator > 0, denominator, 1.) * norm
        scale = _fp8(fitted / a)
        candidate_error = error(codes, scale)
        improve = candidate_error < best_error
        best_codes = torch.where(improve[..., None], codes, best_codes)
        best_scale = torch.where(improve, scale, best_scale)
        best_error = torch.where(improve, candidate_error, best_error)
    return Row16Reconstruction(best_codes.reshape_as(weight), best_scale, a, chosen_factors)


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def offset(row, column, stride: tl.constexpr, swizzled: tl.constexpr):
        if swizzled:
            return (((row // 128 * (stride // 4) + column // 4) * 32
                     + row % 32) * 4 + row % 128 // 32) * 4 + column % 4
        return row * stride + column

    @triton.jit
    def decode(code):
        c = code & 7
        magnitude = tl.where(c < 4, c * .5, tl.where(c == 4, 2., tl.where(c == 5, 3., tl.where(c == 6, 4., 6.))))
        return tl.where((code & 8) != 0, -magnitude, magnitude)

    @triton.jit
    def encode(value):
        x = tl.abs(value)
        code = ((x > .25).to(tl.int32) + (x >= .75).to(tl.int32)
                + (x > 1.25).to(tl.int32) + (x >= 1.75).to(tl.int32)
                + (x > 2.5).to(tl.int32) + (x >= 3.5).to(tl.int32) + (x > 5.).to(tl.int32))
        return code | ((value.to(tl.uint32, bitcast=True) >> 31) << 3)

    @triton.jit
    def fused(W, H, DATA, SCALES, AMAX, N: tl.constexpr,
              WM: tl.constexpr, WN: tl.constexpr, HM: tl.constexpr, HN: tl.constexpr,
              STRIDE: tl.constexpr, SWIZZLED: tl.constexpr, MULTIPLIERS: tl.constexpr,
              CANDIDATES: tl.constexpr, REFINEMENTS: tl.constexpr, SHRINKAGE: tl.constexpr):
        row = tl.program_id(0) * 8 + tl.arange(0, 8)
        group = tl.program_id(1)
        element = tl.arange(0, 16)
        column = group * 16 + element
        w = tl.load(W + row[:, None] * WM + column[None, :] * WN).to(tl.float32)
        h = tl.load(H + row[:, None] * HM + column[None, :] * HN)
        maximum = tl.max(h, 1)
        h = tl.where(maximum[:, None] > 0, tl.div_rn(h, tl.where(maximum[:, None] > 0, maximum[:, None], 1.)), 1.)
        if SHRINKAGE > 0:
            mean_h = tl.sum(h, 1) * (1. / 16.)
            h = (1. - SHRINKAGE) * h + SHRINKAGE * mean_h[:, None]
        norm = tl.max(tl.abs(w), 1)
        norm = tl.where(norm > 0, norm, 1.)
        normalized = tl.div_rn(w, norm[:, None])
        a = tl.load(AMAX) * (1. / 2688.)
        packed = tl.load(DATA + row[:, None] * (N // 2) + column[None, :] // 2).to(tl.int32)
        codes = (packed >> ((element[None, :] % 2) * 4)) & 15
        scale_byte = tl.load(SCALES + offset(row, group, STRIDE, SWIZZLED))
        scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        residual = tl.div_rn(decode(codes) * (a * scale[:, None]), norm[:, None]) - normalized
        best_error = tl.sum(h * (residual * residual), 1)
        for candidate in tl.static_range(CANDIDATES):
            new_codes = encode(normalized * MULTIPLIERS[candidate])
            q = decode(new_codes)
            numerator = tl.sum((h * q) * normalized, 1)
            denominator = tl.sum(h * (q * q), 1)
            fitted = tl.div_rn(numerator, tl.where(denominator > 0, denominator, 1.)) * norm
            new_scale = tl.minimum(tl.maximum(tl.div_rn(fitted, tl.where(a > 0, a, 1.)), 0.), 448.)
            fp8 = new_scale.to(tl.float8e4nv, fp_downcast_rounding="rtne")
            new_scale = fp8.to(tl.float32)
            residual = tl.div_rn(q * (a * new_scale[:, None]), norm[:, None]) - normalized
            error = tl.sum(h * (residual * residual), 1)
            improve = (a > 0) & (error < best_error)
            codes = tl.where(improve[:, None], new_codes, codes)
            scale_byte = tl.where(improve, fp8.to(tl.uint8, bitcast=True), scale_byte)
            best_error = tl.where(improve, error, best_error)
        for refinement in tl.static_range(REFINEMENTS):
            scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            effective = a * scale
            new_codes = encode(tl.div_rn(w, tl.where(effective[:, None] > 0, effective[:, None], 1.)))
            q = decode(new_codes)
            numerator = tl.sum((h * q) * normalized, 1)
            denominator = tl.sum(h * (q * q), 1)
            fitted = tl.div_rn(numerator, tl.where(denominator > 0, denominator, 1.)) * norm
            new_scale = tl.minimum(tl.maximum(tl.div_rn(fitted, tl.where(a > 0, a, 1.)), 0.), 448.)
            fp8 = new_scale.to(tl.float8e4nv, fp_downcast_rounding="rtne")
            new_scale = fp8.to(tl.float32)
            residual = tl.div_rn(q * (a * new_scale[:, None]), norm[:, None]) - normalized
            error = tl.sum(h * (residual * residual), 1)
            improve = (a > 0) & (error < best_error)
            codes = tl.where(improve[:, None], new_codes, codes)
            scale_byte = tl.where(improve, fp8.to(tl.uint8, bitcast=True), scale_byte)
            best_error = tl.where(improve, error, best_error)
        paired = tl.gather(codes, tl.broadcast_to((element ^ 1)[None, :], (8, 16)), 1)
        packed = codes | (paired << 4)
        tl.store(DATA + row[:, None] * (N // 2) + column[None, :] // 2,
                 packed.to(tl.uint8), element[None, :] % 2 == 0)
        tl.store(SCALES + offset(row, group, STRIDE, SWIZZLED), scale_byte)
    return fused
