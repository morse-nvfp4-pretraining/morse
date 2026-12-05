"""Exact copy-only GDN split backward into contiguous time-major projection layout."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import inspect
from pathlib import Path

SECTIONS = (6144, 2048, 16, 16)
WIDTH = sum(SECTIONS)
_KERNEL = None
_FUNCTION = None


def _source_receipt(function):
    filename = inspect.getsourcefile(function)
    source = inspect.getsource(function)
    return {"module": function.__module__, "name": function.__name__,
            "signature": str(inspect.signature(function)),
            "definition_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "file_sha256": hashlib.sha256(Path(filename).read_bytes()).hexdigest() if filename else None}


def matches_native_split(shape, strides, sections, dim):
    if len(shape) != 3 or dim not in (-1, 2):
        return False
    try:
        sections = tuple(sections)
    except TypeError:
        return False
    return (sections == SECTIONS and shape[-1] == WIDTH and
            tuple(strides) == (WIDTH, shape[0] * WIDTH, 1))


def kernel():
    global _KERNEL, tl
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def copy_split_backward(
        G0, G1, G2, G3, OUT,
        A00: tl.constexpr, A01: tl.constexpr, A02: tl.constexpr,
        A10: tl.constexpr, A11: tl.constexpr, A12: tl.constexpr,
        A20: tl.constexpr, A21: tl.constexpr, A22: tl.constexpr,
        A30: tl.constexpr, A31: tl.constexpr, A32: tl.constexpr,
        HAS0: tl.constexpr, HAS1: tl.constexpr, HAS2: tl.constexpr, HAS3: tl.constexpr,
        BATCH: tl.constexpr, ELEMENTS: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = offset < ELEMENTS
        feature = offset % 8224
        row = offset // 8224
        batch, sequence = row % BATCH, row // BATCH
        bits0 = tl.full((BLOCK,), 0, tl.uint16)
        bits1 = tl.full((BLOCK,), 0, tl.uint16)
        bits2 = tl.full((BLOCK,), 0, tl.uint16)
        bits3 = tl.full((BLOCK,), 0, tl.uint16)
        if HAS0:
            bits0 = tl.load(G0 + batch * A00 + sequence * A01 + feature * A02,
                            valid & (feature < 6144), other=0).to(tl.uint16, bitcast=True)
        if HAS1:
            bits1 = tl.load(G1 + batch * A10 + sequence * A11 + (feature - 6144) * A12,
                            valid & (feature >= 6144) & (feature < 8192), other=0).to(tl.uint16, bitcast=True)
        if HAS2:
            bits2 = tl.load(G2 + batch * A20 + sequence * A21 + (feature - 8192) * A22,
                            valid & (feature >= 8192) & (feature < 8208), other=0).to(tl.uint16, bitcast=True)
        if HAS3:
            bits3 = tl.load(G3 + batch * A30 + sequence * A31 + (feature - 8208) * A32,
                            valid & (feature >= 8208), other=0).to(tl.uint16, bitcast=True)
        bits = tl.where(feature < 6144, bits0,
                        tl.where(feature < 8192, bits1, tl.where(feature < 8208, bits2, bits3)))
        tl.store(OUT + offset, bits.to(tl.bfloat16, bitcast=True), valid)

    _KERNEL = copy_split_backward
    return _KERNEL


def backward_copy(gradients, shape, *, device, block_size=2048):
    import torch
    import triton

    if block_size not in (2048, 4096, 8192):
        raise ValueError("split-copy block must be 2048, 4096 or 8192")
    batch, sequence, width = shape
    if width != WIDTH or len(gradients) != 4:
        raise ValueError("split-copy requires the four GDN projection sections")
    output = torch.empty((sequence, batch, width), device=device, dtype=torch.bfloat16)
    pointers, strides, present = [], [], []
    for gradient, section in zip(gradients, SECTIONS):
        present.append(gradient is not None)
        if gradient is None:
            pointers.append(output)
            strides.extend((0, 0, 0))
        else:
            if (tuple(gradient.shape) != (batch, sequence, section)
                    or gradient.dtype != torch.bfloat16 or gradient.device != output.device):
                raise RuntimeError("split gradient shape/dtype/device differs from forward")
            pointers.append(gradient)
            strides.extend(gradient.stride())
    kernel()[(triton.cdiv(output.numel(), block_size),)](
        *pointers, output, *strides, *present, batch, output.numel(), block_size,
        num_warps=4 if block_size == 2048 else 8,
    )
    return output.transpose(0, 1)


def split_function():
    global _FUNCTION
    if _FUNCTION is not None:
        return _FUNCTION
    import torch

    class TimeMajorSplit(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, block_size):
            ctx.shape, ctx.device, ctx.block_size = tuple(value.shape), value.device, block_size
            ctx.set_materialize_grads(False)
            return torch.split(value, SECTIONS, dim=-1)

        @staticmethod
        def backward(ctx, *gradients):
            return backward_copy(gradients, ctx.shape, device=ctx.device, block_size=ctx.block_size), None

    _FUNCTION = TimeMajorSplit
    return _FUNCTION


def time_major_split(value, *, block_size=2048):
    import torch
    if not matches_native_split(value.shape, value.stride(), SECTIONS, -1):
        raise RuntimeError("time-major split requires the transposed GDN projection view")
    if value.dtype != torch.bfloat16 or not value.is_cuda:
        raise RuntimeError("time-major split requires BF16 CUDA input")
    return split_function().apply(value, block_size)


class TorchSplitProxy:
    def __init__(self, module, proof):
        self.module, self.proof = module, proof

    def __getattr__(self, name):
        return getattr(self.module, name)

    def split(self, tensor, split_size_or_sections, dim=0):
        active = (not self.proof.disable_depth and self.module.is_grad_enabled()
                  and isinstance(tensor, self.module.Tensor) and tensor.requires_grad
                  and tensor.is_cuda and tensor.dtype == self.module.bfloat16
                  and matches_native_split(tensor.shape, tensor.stride(), split_size_or_sections, dim))
        if not active:
            self.proof.baseline_calls += 1
            return self.module.split(tensor, split_size_or_sections, dim=dim)
        result = time_major_split(tensor, block_size=self.proof.block_size)
        self.proof.calls += 1
        key = str((tuple(tensor.shape), tuple(tensor.stride())))
        self.proof.calls_by_geometry[key] = self.proof.calls_by_geometry.get(key, 0) + 1
        return result


class SplitProof:
    def __init__(self, block_size=2048):
        if block_size not in (2048, 4096, 8192):
            raise ValueError("invalid split-copy block")
        self.block_size, self.disable_depth, self.installed = block_size, 0, False
        self.reset_counts()

    def reset_counts(self):
        self.calls = self.baseline_calls = 0
        self.calls_by_geometry = {}

    @contextmanager
    def disabled(self):
        self.disable_depth += 1
        try:
            yield
        finally:
            self.disable_depth -= 1

    def evidence(self):
        return {"mode": "time_major_split_copy", "block_size": self.block_size,
                "calls": self.calls, "baseline_bypass_calls": self.baseline_calls,
                "calls_by_geometry": dict(self.calls_by_geometry), "installed": self.installed,
                "original_split": self.original_split_receipt,
                "gdn_source": self.gdn_receipt, "source_sha256": self.source_sha256}

    def install(self):
        import torch
        self.gdn = importlib.import_module("megatron.core.ssm.gated_delta_net.gdn")
        if self.gdn.torch is not torch:
            raise RuntimeError("GDN Torch binding is already proxied or replaced")
        self.original = self.gdn.torch
        self.original_split_receipt = _source_receipt(inspect.unwrap(torch.split))
        self.gdn_receipt = _source_receipt(self.gdn.GatedDeltaNet.forward)
        self.source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.proxy = TorchSplitProxy(torch, self)
        self.gdn.torch = self.proxy
        self.installed = True
        return self

    def close(self):
        if not self.installed:
            return
        if self.gdn.torch is not self.proxy:
            raise RuntimeError("GDN Torch binding changed while split adapter was active")
        self.gdn.torch = self.original
        self.installed = False


@contextmanager
def gdn_split_runtime(block_size=2048):
    proof = SplitProof(block_size).install()
    try:
        yield proof
    finally:
        proof.close()
