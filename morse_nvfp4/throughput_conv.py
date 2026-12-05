"""Opt-in FLA CUDA/mixed causal depthwise convolution dispatcher for Qwen3.5 GDN layers."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import inspect
from pathlib import Path


def _source_receipt(function):
    filename = inspect.getsourcefile(function)
    source = inspect.getsource(function)
    return {"module": function.__module__, "name": function.__name__,
            "signature": str(inspect.signature(function)),
            "definition_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "file_sha256": hashlib.sha256(Path(filename).read_bytes()).hexdigest() if filename else None}


def dependencies():
    gdn = importlib.import_module("megatron.core.ssm.gated_delta_net.gdn")
    cuda = importlib.import_module("fla.modules.conv.cuda.ops")
    original = gdn.causal_conv1d
    signature = inspect.signature(original)
    if "backend" not in signature.parameters or signature.parameters["backend"].default != "triton":
        raise RuntimeError("installed FLA convolution must expose backend='triton'")
    if cuda.causal_conv1d_bwd_function is None or cuda.causal_conv1d_fn_cuda is None:
        raise RuntimeError("installed causal-conv1d CUDA forward/backward is unavailable")
    return gdn, original, cuda


def validate_call(bound, channels=6144):
    import torch

    value, weight = bound.arguments["x"], bound.arguments["weight"]
    if value.ndim != 3 or value.shape[-1] != channels or tuple(weight.shape) != (channels, 4):
        raise RuntimeError(f"convolution adapter requires C={channels}, W=4 geometry")
    if not value.is_cuda or value.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise RuntimeError("convolution adapter requires BF16 CUDA inputs and weights")
    if value.device != weight.device:
        raise RuntimeError("convolution input and weight must share a device")
    for name in ("bias", "residual", "initial_state", "cu_seqlens", "cp_context"):
        if bound.arguments.get(name) is not None:
            raise RuntimeError(f"convolution adapter does not support argument {name}")
    if bound.arguments.get("output_final_state", False):
        raise RuntimeError("convolution adapter requires output_final_state=False")
    if bound.arguments.get("activation") not in ("silu", "swish"):
        raise RuntimeError("convolution adapter requires SiLU activation")
    if bound.arguments.get("backend", "triton") != "triton":
        raise RuntimeError("convolution backend already overridden")


class ConvProof:
    def __init__(self, mode="mix", channels=6144):
        if mode not in ("mix", "cuda"):
            raise ValueError("convolution mode must be mix or cuda")
        self.mode, self.installed, self.disable_depth = mode, False, 0
        self.channels = channels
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
        return {"mode": self.mode, "calls": self.calls, "baseline_bypass_calls": self.baseline_calls,
                "calls_by_geometry": dict(self.calls_by_geometry), "original": self.original_receipt,
                "cuda_forward": self.forward_receipt, "cuda_backward": self.backward_receipt,
                "installed": self.installed}

    def install(self):
        import torch

        self.gdn, self.original, cuda = dependencies()
        if getattr(self.gdn, "_morse_conv_adapter", None) is not None:
            raise RuntimeError("convolution adapter is already installed")
        self.signature = inspect.signature(self.original)
        self.original_receipt = _source_receipt(inspect.unwrap(self.original))
        self.forward_receipt = _source_receipt(cuda.causal_conv1d_cuda)
        self.backward_receipt = _source_receipt(cuda.FastCausalConv1dFn)

        def replacement(*args, **kwargs):
            if self.disable_depth or not torch.is_grad_enabled():
                self.baseline_calls += 1
                return self.original(*args, **kwargs)
            bound = self.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            validate_call(bound, self.channels)
            bound.arguments["backend"] = self.mode
            value = bound.arguments["x"]
            key = str((tuple(value.shape), tuple(value.stride()), str(value.dtype)))
            result = self.original(*bound.args, **bound.kwargs)
            self.calls += 1
            self.calls_by_geometry[key] = self.calls_by_geometry.get(key, 0) + 1
            return result

        self.replacement = replacement
        self.gdn.causal_conv1d = replacement
        self.gdn._morse_conv_adapter = self
        self.installed = True
        return self

    def close(self):
        if not self.installed:
            return
        if self.gdn.causal_conv1d is not self.replacement:
            raise RuntimeError("GDN convolution alias changed while adapter was active")
        self.gdn.causal_conv1d = self.original
        del self.gdn._morse_conv_adapter
        self.installed = False


@contextmanager
def conv_runtime(mode="mix", channels=6144):
    proof = ConvProof(mode, channels).install()
    try:
        yield proof
    finally:
        proof.close()
