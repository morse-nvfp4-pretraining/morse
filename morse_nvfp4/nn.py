"""Drop-in PyTorch & Transformer Engine integration for Morse NVFP4 training.

Provides two entry points:

1. Pure-PyTorch exact NVFP4 simulation (runs on CPU, Apple Silicon, or any CUDA GPU):
   - ``MorseLinear``: drop-in ``torch.nn.Linear`` subclass with deterministic Morse forward and
     unbiased Haar-rotated, scale-shifted backward passes.
   - ``patch_linear(model, rule="4d")``: in-place replacement of ``nn.Linear`` layers preserving
     exact ``state_dict`` keys and parameter tensors.

2. Fused NVIDIA Blackwell (``sm_100a``) Transformer Engine integration:
   - ``patch_transformer_engine(model, tokens=..., rule="4d")``: binds ``transformer_engine.pytorch.Linear``
     and ``LayerNormLinear`` modules to the production Blackwell ``tcgen05`` Morse kernels feeding
     stock Transformer Engine NVFP4 GEMMs.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import morse
from .quartet2_backward import _values


def _pad_last(x: torch.Tensor, multiple: int) -> tuple[torch.Tensor, int]:
    """Zero-pad the last dimension to a multiple of ``multiple``."""
    extra = (-x.shape[-1]) % multiple
    if extra == 0:
        return x, 0
    return F.pad(x, (0, extra)), extra


def encode_morse_forward(x: torch.Tensor, *, rule: str = "4d") -> torch.Tensor:
    """Deterministic Morse forward quantization (R = I, u = 0, c = 1) along the last dimension."""
    if rule not in morse.RULES:
        raise ValueError(f"unsupported Morse rule {rule!r}; expected one of {morse.RULES}")
    orig_shape = x.shape
    orig_dtype = x.dtype
    mat = x.reshape(-1, orig_shape[-1]).float()
    padded, extra = _pad_last(mat, morse.GROUP)
    codes, scale = morse.quantize(padded, 1.0, 1.0, rule)
    max_scale = scale.max()
    if float(max_scale) > 0:
        k = morse.shift(max_scale).float()
        stored = (scale * torch.exp2(-k)).to(torch.float8_e4m3fn).float() * torch.exp2(k)
    else:
        stored = scale
    out = _values(codes) * stored.repeat_interleave(morse.GROUP, dim=1)
    if extra:
        out = out[:, :-extra]
    return out.reshape(orig_shape).to(orig_dtype)


def _sample_tile_rotation(
    device: torch.device,
    *,
    block: int = morse.ROTATION_BLOCK,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a 128x128 orthogonal tile rotation matching the paper and Blackwell kernels.

    For ``block=64`` (the default), builds a 128x128 block-diagonal matrix with two independent
    Haar-random O(64) blocks on the diagonal; for ``block=128``, samples one Haar O(128) matrix.
    """
    if block not in (64, 128):
        raise ValueError(f"unsupported rotation_block {block}; expected 64 or 128")
    return morse.rotations(1, device=device, generator=generator, block=block)[0]


def _rotate_and_quantize_backward(
    matrix: torch.Tensor,
    rotation: torch.Tensor,
    *,
    rule: str = "4d",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Rotate 2D matrix along dim 1 by 128x128 ``rotation``, Morse-quantize, and return rotated view."""
    tile = rotation.shape[0]
    rows, cols = matrix.shape
    rotated = (matrix.reshape(rows, cols // tile, tile) @ rotation).reshape(rows, cols)
    u = torch.rand(1, device=matrix.device, generator=generator, dtype=torch.float32)
    base = torch.exp2(u)
    inv_base = torch.exp2(-u)
    codes, scale = morse.quantize(rotated, base, inv_base, rule)
    max_scale = scale.max()
    if float(max_scale) > 0:
        k = morse.shift(max_scale).float()
        stored = (scale * torch.exp2(-k)).to(torch.float8_e4m3fn).float() * torch.exp2(k)
    else:
        stored = scale
    decoded = _values(codes) * (stored * base).repeat_interleave(morse.GROUP, dim=1)
    return decoded / morse.CONSTANTS[rule]


class _MorseLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        rule: str,
        forward_nvfp4: bool,
        backward_nvfp4: bool,
        rotation_block: int,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        x2d = x.reshape(-1, x.shape[-1])
        if forward_nvfp4:
            x_q = encode_morse_forward(x2d, rule=rule)
            w_q = encode_morse_forward(weight, rule=rule)
        else:
            x_q = x2d
            w_q = weight

        out = F.linear(x_q.to(orig_dtype), w_q.to(orig_dtype), bias)
        ctx.save_for_backward(x_q, w_q)
        ctx.x_shape = x.shape
        ctx.has_bias = bias is not None
        ctx.rule = rule
        ctx.backward_nvfp4 = backward_nvfp4
        ctx.rotation_block = rotation_block
        return out.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_saved, w_saved = ctx.saved_tensors
        orig_dtype = grad_output.dtype
        dy = grad_output.reshape(-1, grad_output.shape[-1])

        grad_bias = dy.sum(dim=0).to(orig_dtype) if ctx.has_bias else None

        if not ctx.backward_nvfp4:
            grad_input = (dy @ w_saved).reshape(ctx.x_shape).to(orig_dtype) if ctx.needs_input_grad[0] else None
            grad_weight = (dy.T @ x_saved).to(orig_dtype) if ctx.needs_input_grad[1] else None
            return grad_input, grad_weight, grad_bias, None, None, None, None

        block = ctx.rotation_block
        rule = ctx.rule
        dy_f = dy.float()
        # One shared 128x128 tile rotation (two independent O(64) blocks when block=64) across both backward GEMMs.
        r = _sample_tile_rotation(dy.device, block=block)

        # dX = Morse(dY * R) @ Morse(W^T * R)^T  (contracts over out_features N)
        if ctx.needs_input_grad[0]:
            dy_n, _ = _pad_last(dy_f, morse.BLOCK)
            wt_n, _ = _pad_last(w_saved.float().T, morse.BLOCK)
            q_dy_n = _rotate_and_quantize_backward(dy_n, r, rule=rule)
            q_wt_n = _rotate_and_quantize_backward(wt_n, r, rule=rule)
            grad_input = (q_dy_n @ q_wt_n.T).reshape(ctx.x_shape).to(orig_dtype)
        else:
            grad_input = None

        # dW = Morse(dY^T * R) @ Morse(X^T * R)^T  (contracts over batch/tokens M)
        if ctx.needs_input_grad[1]:
            dyt_m, _ = _pad_last(dy_f.T, morse.BLOCK)
            xt_m, _ = _pad_last(x_saved.float().T, morse.BLOCK)
            q_dyt_m = _rotate_and_quantize_backward(dyt_m, r, rule=rule)
            q_xt_m = _rotate_and_quantize_backward(xt_m, r, rule=rule)
            grad_weight = (q_dyt_m @ q_xt_m.T).to(orig_dtype)
        else:
            grad_weight = None

        return grad_input, grad_weight, grad_bias, None, None, None, None


def morse_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    rule: str = "4d",
    forward_nvfp4: bool = True,
    backward_nvfp4: bool = True,
    rotation_block: int = morse.ROTATION_BLOCK,
) -> torch.Tensor:
    """Functional drop-in replacement for ``torch.nn.functional.linear`` with Morse NVFP4 simulation."""
    if rule not in morse.RULES:
        raise ValueError(f"unsupported Morse rule {rule!r}; expected one of {morse.RULES}")
    if rotation_block not in (64, 128):
        raise ValueError(f"unsupported rotation_block {rotation_block}; expected 64 or 128")
    return _MorseLinearFunction.apply(
        input, weight, bias, rule, forward_nvfp4, backward_nvfp4, rotation_block
    )


class MorseLinear(nn.Linear):
    """Drop-in ``nn.Linear`` using exact Morse NVFP4 forward and unbiased backward simulation.

    Runs on CPU, MPS, or any CUDA GPU without requiring Transformer Engine or Megatron.
    Preserves exact ``weight`` and ``bias`` parameter names for ``state_dict`` compatibility.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        *,
        rule: str = "4d",
        forward_nvfp4: bool = True,
        backward_nvfp4: bool = True,
        rotation_block: int = morse.ROTATION_BLOCK,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        if rule not in morse.RULES:
            raise ValueError(f"unsupported Morse rule {rule!r}; expected one of {morse.RULES}")
        if rotation_block not in (64, 128):
            raise ValueError(f"unsupported rotation_block {rotation_block}; expected 64 or 128")
        self.rule = rule
        self.forward_nvfp4 = forward_nvfp4
        self.backward_nvfp4 = backward_nvfp4
        self.rotation_block = rotation_block

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        rule: str = "4d",
        forward_nvfp4: bool = True,
        backward_nvfp4: bool = True,
        rotation_block: int = morse.ROTATION_BLOCK,
    ) -> "MorseLinear":
        """Wrap an existing ``nn.Linear`` sharing its exact weight and bias Parameter objects."""
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
            rule=rule,
            forward_nvfp4=forward_nvfp4,
            backward_nvfp4=backward_nvfp4,
            rotation_block=rotation_block,
        )
        mod.weight = linear.weight
        mod.bias = linear.bias
        return mod

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return morse_linear(
            input,
            self.weight,
            self.bias,
            rule=self.rule,
            forward_nvfp4=self.forward_nvfp4,
            backward_nvfp4=self.backward_nvfp4,
            rotation_block=self.rotation_block,
        )

    def extra_repr(self) -> str:
        base = super().extra_repr()
        return (
            f"{base}, rule={self.rule!r}, forward_nvfp4={self.forward_nvfp4}, "
            f"backward_nvfp4={self.backward_nvfp4}, rotation_block={self.rotation_block}"
        )


def patch_linear(
    model: nn.Module,
    *,
    rule: str = "4d",
    forward_nvfp4: bool = True,
    backward_nvfp4: bool = True,
    rotation_block: int = morse.ROTATION_BLOCK,
    exclude: Sequence[str] = ("lm_head", "embed", "wte", "wpe"),
    min_dim: int = 16,
) -> dict[str, list[str]]:
    """Replace ``nn.Linear`` layers in ``model`` with ``MorseLinear`` in-place.

    Any module whose qualified name contains a substring from ``exclude``, or whose ``in_features``
    or ``out_features`` is smaller than ``min_dim``, is left untouched.

    Returns ``{"patched": [...], "skipped": [...]}`` with full qualified module names.
    """
    patched: list[str] = []
    skipped: list[str] = []
    exclude_lower = tuple(s.lower() for s in exclude)

    def _walk(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if type(child) is nn.Linear:
                name_l = full_name.lower()
                if any(tok in name_l for tok in exclude_lower) or min(child.in_features, child.out_features) < min_dim:
                    skipped.append(full_name)
                else:
                    setattr(
                        parent,
                        child_name,
                        MorseLinear.from_linear(
                            child,
                            rule=rule,
                            forward_nvfp4=forward_nvfp4,
                            backward_nvfp4=backward_nvfp4,
                            rotation_block=rotation_block,
                        ),
                    )
                    patched.append(full_name)
            elif isinstance(child, MorseLinear):
                patched.append(full_name)
            else:
                _walk(child, full_name)

    _walk(model, "")
    return {"patched": patched, "skipped": skipped}


@contextmanager
def patch_transformer_engine(
    model: nn.Module,
    *,
    tokens: int,
    rule: str = "4d",
    forward_nvfp4: bool = True,
    weight_cache: str = "per_forward",
    exclude: Iterable[str] = (),
):
    """Context manager enabling fused Blackwell ``sm_100a`` Morse kernels on TE Linear modules.

    Requires NVIDIA Transformer Engine and a Blackwell (``sm_100a``) GPU, BF16 weights/inputs,
    and fixed microbatch token count ``tokens`` (``batch_size * seq_len``). For multi-microbatch
    weight caching pass ``weight_cache="per_update"`` and bracket each optimizer step with
    ``adapter.begin_update()`` / ``adapter.end_update()``.
    """
    if rule not in morse.RULES:
        raise ValueError(f"unsupported Morse rule {rule!r}; expected one of {morse.RULES}")
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("tokens must be a positive integer (batch_size * seq_len)")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError(
            "patch_transformer_engine requires an NVIDIA Blackwell (sm_100a, compute capability 10.0) GPU. "
            "On CPU or non-Blackwell GPUs, use morse_nvfp4.patch_linear(model) for exact simulation."
        )
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import NVFP4BlockScaling
    from .ablation import quartet2_ablation_runtime

    exclude_set = set(exclude)
    modules: dict[str, nn.Module] = {}
    shapes: dict[str, tuple[int, int]] = {}
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if cls_name in ("Linear", "LayerNormLinear") and "transformer_engine" in type(mod).__module__:
            if not any(ex in name for ex in exclude_set):
                modules[name] = mod
                shapes[name] = (int(mod.weight.shape[0]), int(mod.weight.shape[1]))
    if not modules:
        raise ValueError("No Transformer Engine Linear or LayerNormLinear modules found in model")

    forward_mode = f"morse_{rule}" if forward_nvfp4 else "bf16"
    cache_mode = weight_cache if forward_nvfp4 else "per_forward"
    with quartet2_ablation_runtime(
        backward=f"morse_{rule}",
        forward=forward_mode,
        weight_cache=cache_mode,
    ) as adapter:
        adapter.bind_modules(modules, shapes, tokens=tokens)
        adapter.set_proof_enabled(False)
        with te.fp8_autocast(enabled=True, fp8_recipe=NVFP4BlockScaling()):
            yield adapter


__all__ = [
    "MorseLinear",
    "encode_morse_forward",
    "morse_linear",
    "patch_linear",
    "patch_transformer_engine",
]
