"""TE GEMM operand precision observer and BF16 evaluation graph context."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from functools import wraps
import importlib
import math

from .evidence import bare_name, preserve_rng


def matrix_shape(shape):
    return (math.prod(shape[:-1]), shape[-1]) if len(shape) >= 2 else ()


@contextmanager
def bf16_graph(native):
    """Run the model in eval-mode BF16 without changing training precision state or RNG."""
    from transformer_engine.pytorch import fp8_autocast
    missing, saved = object(), []
    modules = list(native.modules())
    configs = {id(module.config): module.config for module in modules if hasattr(module, "config")}
    try:
        for config in configs.values():
            for name in ("fp4", "fp8", "timers"):
                value = getattr(config, name, missing)
                saved.append((config, name, value))
                if value is not missing:
                    setattr(config, name, None)
        for module in modules:
            saved.append((module, "training", module.training))
            module.training = False
            for name in ("fp8", "fp8_calibration", "fp8_initialized"):
                value = getattr(module, name, missing)
                if value is not missing:
                    saved.append((module, name, value))
        with preserve_rng(), fp8_autocast(enabled=False):
            yield
    finally:
        for obj, name, value in reversed(saved):
            if value is not missing:
                setattr(obj, name, value)


class PrecisionProof:
    """Verify per-module forward and shape-multiplicity backward GEMM precision on dense hidden linears."""

    def __init__(self, context, spec, precision, bf16_modules=frozenset(), adapter_types=()):
        import torch
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Tensor
        from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
        from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage

        self.torch, self.precision, self.adapter_types = torch, precision, tuple(adapter_types)
        self.fp4_types = (NVFP4Tensor, NVFP4TensorStorage)
        self.fp8_types = (MXFP8Tensor, MXFP8TensorStorage)
        self.storage_type = (NVFP4TensorStorage, MXFP8TensorStorage)
        self.quantized = {"nvfp4": "fp4", "mxfp8": "fp8", "bf16": "bf16"}[precision]
        cfg = context.state.cfg
        self.microbatches = cfg.train.global_batch_size // (cfg.data_parallel_size * cfg.train.micro_batch_size)
        self.tokens = cfg.train.micro_batch_size * cfg.model.seq_length
        expected = spec.hidden_linear_shapes()
        named = {bare_name(name): module for name, module in context.model[0].named_modules()}
        self.modules = {name: named[name] for name in expected if name in named}
        if set(self.modules) != set(expected):
            raise RuntimeError("missing hidden projection modules for TE precision verification")
        for name, module in self.modules.items():
            if tuple(module.weight.shape) != expected[name] or module.weight.dtype != torch.bfloat16:
                raise RuntimeError(f"unexpected projection storage: {name}")
        self.bf16_modules = set(bf16_modules)
        if not self.bf16_modules <= set(self.modules) or (self.bf16_modules and precision != "nvfp4"):
            raise RuntimeError("BF16 modules must be hidden linears of an NVFP4 model")
        self.expected, self.multiplicity = expected, Counter(expected.values())
        self.bf16_multiplicity = Counter(expected[name] for name in self.bf16_modules)
        self.kinds = Counter()
        self.forward_counts, self.counts = Counter(), Counter()
        self.forward_kinds = {}
        self.operands, self.errors, self.stack = Counter(), [], []
        self.handles, self.patches = [], []

    def shape(self, value):
        if isinstance(value, self.storage_type):
            return tuple(value.size())
        return tuple(getattr(value, "shape", ()))

    def install(self):
        if self.handles or self.patches:
            raise RuntimeError("precision observer already installed")
        try:
            for name, module in self.modules.items():
                def before(_module, _args, name=name):
                    self.stack.append(name)

                def after(_module, _args, _result, name=name):
                    if not self.stack or self.stack.pop() != name:
                        self.errors.append(f"unbalanced projection hook: {name}")
                self.handles.extend([module.register_forward_pre_hook(before),
                                     module.register_forward_hook(after, always_call=True)])
            for path in ("transformer_engine.pytorch.module.linear",
                         "transformer_engine.pytorch.module.layernorm_linear"):
                module = importlib.import_module(path)
                original = module.general_gemm

                def wrapper(original):
                    @wraps(original)
                    def observed(a, b, *args, **kwargs):
                        result = original(a, b, *args, **kwargs)
                        self.observe(a, b, kwargs)
                        return result
                    return observed
                observed = wrapper(original)
                module.general_gemm = observed
                self.patches.append((module, "general_gemm", original, observed))
        except BaseException:
            self.close()
            raise

    def kind(self, value):
        if self.adapter_types and isinstance(value, self.adapter_types):
            return "adapter"
        if isinstance(value, self.fp4_types):
            return "fp4"
        if isinstance(value, self.fp8_types):
            return "fp8"
        if isinstance(value, self.torch.Tensor) and value.dtype == self.torch.bfloat16:
            return "bf16"
        return f"{type(value).__name__}:{getattr(value, 'dtype', None)}"

    def observe(self, a, b, kwargs):
        layout, grad = kwargs.get("layout", "TN"), bool(kwargs.get("grad", False))
        sa, sb = matrix_shape(self.shape(a)), matrix_shape(self.shape(b))
        ka, kb = self.kind(a), self.kind(b)
        if not grad and layout == "TN":
            if not self.stack:
                return
            name = self.stack[-1]
            shape = self.expected[name]
            if sa != shape or sb != (self.tokens, shape[1]):
                self.errors.append(f"{name}: forward GEMM shape {sa} x {sb}")
                return
            self.forward_counts[name] += 1
            self.forward_kinds.setdefault(name, set()).update((ka, kb))
            phase = "fprop"
            expected_kind = "bf16" if name in self.bf16_modules else self.quantized
        elif grad and layout == "NN":
            shape = sa
            if shape not in self.multiplicity or sb != (self.tokens, shape[0]):
                return
            phase = "dgrad"
            expected_kind = None if self.bf16_modules else self.quantized
        elif grad and layout == "NT":
            if sa[0] != self.tokens or sb[0] != self.tokens:
                return
            shape = (sb[1], sa[1])
            if shape not in self.multiplicity:
                return
            phase = "wgrad"
            expected_kind = None if self.bf16_modules else self.quantized
        else:
            return
        self.counts[(phase, shape)] += 1
        self.operands[(phase, ka, kb)] += 1
        if ka != kb:
            self.errors.append(f"{phase}/{shape}: mismatched operands {ka} vs {kb}")
        elif expected_kind is None:
            if ka not in ("bf16", self.quantized, *(("adapter",) if self.adapter_types else ())):
                self.errors.append(f"{phase}/{shape}: unexpected mixed operand {ka}")
            self.kinds[(phase, shape, ka)] += 1
        elif ka != expected_kind and not (self.adapter_types and expected_kind == self.quantized and ka == "adapter"):
            self.errors.append(f"{phase}/{shape}: expected {expected_kind}, got {ka}")

    def close(self):
        for module, symbol, original, observed in reversed(self.patches):
            if getattr(module, symbol) is not observed:
                self.errors.append("precision observer replaced during verification")
            setattr(module, symbol, original)
        self.patches.clear()
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()

    def finish(self):
        self.close()
        for name in self.modules:
            if self.forward_counts[name] != self.microbatches:
                self.errors.append(f"{name}: missing forward microbatches")
        for shape, count in self.multiplicity.items():
            for phase in ("fprop", "dgrad", "wgrad"):
                if self.counts[(phase, shape)] != count * self.microbatches:
                    self.errors.append(f"{phase}/{shape}: hidden GEMM count differs")
                if self.bf16_modules and phase != "fprop":
                    kept = self.bf16_multiplicity[shape]
                    if (self.kinds[(phase, shape, "bf16")] != kept * self.microbatches
                            or self.kinds[(phase, shape, "fp4")] + self.kinds[(phase, shape, "adapter")]
                            != (count - kept) * self.microbatches):
                        self.errors.append(f"{phase}/{shape}: BF16 final-layer GEMM count differs")
        if self.stack:
            self.errors.append("unclosed forward hook")
        result = {"passed": not self.errors, "precision": self.precision,
                  "hidden_projection_matrices": len(self.modules), "microbatches": self.microbatches,
                  "module_forward_calls": dict(self.forward_counts),
                  "shape_phase_calls": {f"{phase}/{shape}": n for (phase, shape), n in self.counts.items()},
                  "operand_types": {f"{phase}/{a}/{b}": n for (phase, a, b), n in self.operands.items()},
                  "errors": self.errors, "hooks_and_symbols_restored": not self.handles and not self.patches,
                  **({"bf16_final_layer_modules": sorted(self.bf16_modules),
                      "operand_kinds": {f"{phase}/{shape}/{kind}": n for (phase, shape, kind), n in self.kinds.items()}}
                     if self.bf16_modules else {})}
        if not result["passed"]:
            error = RuntimeError("TE precision verification failed")
            error.evidence = result
            raise error
        return result


def run_in_bf16(modules):
    """Run selected modules with TE quantization disabled (BF16 Fprop, Dgrad, Wgrad)."""
    from transformer_engine.pytorch.quantization import autocast
    for module in modules:
        if getattr(module, "bf16_projection", False):
            raise RuntimeError("BF16 projection wrapped twice")
        forward = module.forward

        @wraps(forward)
        def bf16_forward(*args, forward=forward, **kwargs):
            with autocast(enabled=False):
                return forward(*args, **kwargs)
        module.forward, module.bf16_projection = bf16_forward, True
