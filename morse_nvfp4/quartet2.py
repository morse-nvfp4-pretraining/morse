"""Scoped Transformer Engine quantizer and GEMM adapter for Quartet II and Morse NVFP4 training.

The storage carrier holds packed NVFP4 forward payloads; TE saves those buffers for backward so
requantization consumes the exact forward bits. Padding applies only along the contracting dimension
at the GEMM boundary, leaving Megatron's FP32 main_grad accumulation untouched.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from functools import wraps
from importlib import import_module
import math

import torch

from .models import bare_name, get_spec


SYMBOL_MODULES = {
    "linear": "transformer_engine.pytorch.module.linear",
    "layernorm_linear": "transformer_engine.pytorch.module.layernorm_linear",
}


def _has_layernorm(name):
    return name.endswith(("self_attention.linear_qkv", "self_attention.in_proj", "mlp.linear_fc1"))


def _matrix_shape(shape):
    shape = tuple(shape)
    return (math.prod(shape[:-1]), shape[-1]) if len(shape) >= 2 else ()


def _carrier_type(storage_base):
    class PackedOperand(storage_base):
        """Opaque quantized storage; only this adapter materializes GEMM views."""
        custom = True

        def __init__(self, owner, name, ticket, role, shape, payloads):
            self.owner, self.name, self.ticket, self.role = owner, name, ticket, role
            self._shape, self.payloads = torch.Size(shape), tuple(payloads)
            self._dtype, self._quantizer = torch.bfloat16, None

        @property
        def dtype(self):
            return self._dtype

        @property
        def device(self):
            return self.payloads[0].data.device

        def size(self, dim=None):
            return self._shape if dim is None else self._shape[dim]

        def update_usage(self, rowwise_usage=None, columnwise_usage=None):
            if self.payloads is None:
                raise RuntimeError("saved NVFP4 storage has not been restored")

        def get_usages(self):
            return {"rowwise": True, "columnwise": True}

        def dequantize(self, *args, **kwargs):
            raise RuntimeError("direct dequantization of packed carrier is disabled")

        def clear(self):
            self.payloads = None

        def get_data_tensors(self):
            return [] if self.payloads is None else [tensor for payload in self.payloads
                for tensor in (payload.data, payload.scales, payload.tensor_scale)]

        def prepare_for_saving(self):
            saved, specs = [], []
            for payload in self.payloads:
                saved.extend((payload.data, payload.scales, payload.tensor_scale))
                specs.append((type(payload), tuple(payload.original_shape), tuple(payload.padded_shape)))
            shell = type(self)(self.owner, self.name, self.ticket, self.role, self.shape, ())
            shell.payloads, shell._saved_specs = None, specs
            return saved, shell

        def restore_from_saved(self, tensors):
            payloads = []
            for cls, original, padded in self._saved_specs:
                data, scales, scale, *tensors = tensors
                payloads.append(cls(data=data, scales=scales, tensor_scale=scale,
                                    original_shape=original, padded_shape=padded))
            self.payloads = tuple(payloads)
            return tensors

    return PackedOperand


def _quantizer_type(base):
    class QuartetQuantizer(base):
        custom = True

        def __init__(self, source, owner, name, role):
            super().__init__(rowwise=source.rowwise_usage, columnwise=source.columnwise_usage)
            self.source, self.owner, self.name, self.role = source, owner, name, role
            self.internal, self.optimize_for_gemm = source.internal, source.optimize_for_gemm

        def quantize_impl(self, tensor):
            return self.owner._encode(self, tensor)

        def copy(self):
            result = type(self)(self.source.copy(), self.owner, self.name, self.role)
            result.set_usage(rowwise=self.rowwise_usage, columnwise=self.columnwise_usage)
            result.internal, result.optimize_for_gemm = self.internal, self.optimize_for_gemm
            return result

        def _get_compatible_recipe(self):
            return self.source._get_compatible_recipe()

        def is_quantizable(self, tensor):
            return self.source.is_quantizable(tensor)

        def is_requantization_safe(self):
            return False

        def update_quantized(self, *args, **kwargs):
            raise RuntimeError("cached TE weight workspace is not supported on this quantizer")

    return QuartetQuantizer


class Quartet2Adapter:
    def __init__(self, *, backend="optimized"):
        from transformer_engine.common.recipe import NVFP4BlockScaling
        from transformer_engine.pytorch.quantization import NVFP4BlockScalingRecipeState, FP8GlobalStateManager
        from transformer_engine.pytorch.quantized_tensor import Quantizer, QuantizedTensorStorage
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
        from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage
        from transformer_engine.pytorch.constants import DType

        from .quartet2_native import recipe_settings
        if isinstance(backend, str) and backend not in ("reference", "optimized"):
            raise ValueError("Quartet II backend must be reference or optimized")
        self.settings = recipe_settings()
        self.backend_mode = backend if isinstance(backend, str) else "injected"
        self.backend = None if isinstance(backend, str) else backend
        self.proof_enabled = True
        self.state_type, self.manager, self.recipe_type = NVFP4BlockScalingRecipeState, FP8GlobalStateManager, NVFP4BlockScaling
        self.native_quantizer, self.storage_type, self.fp4_dtype = NVFP4Quantizer, NVFP4TensorStorage, DType.kFloat4E2M1
        self.carrier_type, self.wrapper_type = _carrier_type(QuantizedTensorStorage), _quantizer_type(Quantizer)
        self.modules, self.shapes, self.symbols = {}, {}, {}
        self.handles, self.patches, self.policies, self.stack = [], [], [], []
        self.pending, self.output_handles = {}, {}
        self.active, self.observer = None, None
        self.bound = self.closed = False
        self.sequence = 0
        self.counts, self.receipts, self.accumulation = {}, {}, Counter()
        self.original_factory = self.state_type.make_quantizers

        @wraps(self.original_factory)
        def make_quantizers(state):
            quantizers = self.original_factory(state)
            if self.stack and self.stack[-1]["train"]:
                name = self.stack[-1]["name"]
                self._wrap_group(quantizers, name, state.mode, getattr(state, "roles", None))
            return quantizers

        self.factory = make_quantizers
        self.state_type.make_quantizers = self.factory

    def _wrap_group(self, quantizers, name, mode, roles=None):
        defaults = ("input", "weight", "output") if mode == "forward" else ("grad_output", "grad_input")
        for index, source in enumerate(quantizers):
            role = getattr(roles[index], "tensor_type", None) if roles is not None else None
            if role not in ("input", "weight", "output", "grad_output", "grad_input", "grad_weight"):
                role = defaults[index % len(defaults)]
            if role not in ("input", "weight", "grad_output") or source is None:
                continue
            if isinstance(source, self.wrapper_type):
                if source.owner is not self or source.name != name or source.role != role:
                    raise RuntimeError("quantizer ownership changed")
                continue
            if type(source) is not self.native_quantizer:
                raise RuntimeError("expected native NVFP4Quantizer slot")
            quantizers[index] = self.wrapper_type(source, self, name, role)

    def bind(self, context, *, model_name="qwen3.5-0.8b"):
        """Bind all hidden projections of a dense data-parallel model (excluding BF16 final layers)."""
        cfg = context.state.cfg
        spec = get_spec(model_name)
        if (cfg.data_parallel_size < 1
                or any(getattr(cfg.model, key) != 1 for key in (
                    "tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size"))):
            raise ValueError("dense NVFP4 adapter requires pure data parallelism (TP=PP=CP=1)")
        if (getattr(cfg.model, "cuda_graph_impl", "none") != "none"
                or getattr(cfg.model, "recompute_granularity", None) is not None
                or getattr(cfg.model, "tp_comm_overlap", False)
                or getattr(cfg.model, "sequence_parallel", False)
                or getattr(cfg.model, "cpu_offloading", False)):
            raise ValueError("adapter requires eager non-recomputed linears without offloading")
        chunks = context.model if isinstance(context.model, list) else [context.model]
        if len(chunks) != 1:
            raise ValueError("adapter requires one full model chunk")
        if getattr(cfg.model, "first_last_layers_bf16", False) and getattr(cfg.model, "num_layers_at_start_in_bf16", 0):
            raise ValueError("only final layers may be kept in BF16")
        kept = int(cfg.model.num_layers_at_end_in_bf16) if getattr(cfg.model, "first_last_layers_bf16", False) else 0
        expected = {name: tuple(shape) for name, shape in spec.hidden_linear_shapes().items()
                    if not kept or int(name.split(".")[2]) < spec.num_layers - kept}
        row = "TERowParallelLinearLayerNorm" if spec.family == "gemma" else "TERowParallelLinear"
        modules = {}
        for raw, module in chunks[0].named_modules():
            name = bare_name(raw)
            if name not in expected:
                continue
            wanted = "TELayerNormColumnParallelLinear" if _has_layernorm(name) else row
            if (name in modules or type(module).__name__ != wanted or (wanted == "TERowParallelLinearLayerNorm"
                    and type(getattr(module, "post_layernorm", None)).__name__ != "RMSNorm")):
                raise ValueError(f"unsupported hidden module: {name}")
            modules[name] = module
        return self.bind_modules(modules, expected,
                                 tokens=int(cfg.train.micro_batch_size) * int(cfg.model.seq_length))

    def bind_modules(self, modules, expected_shapes, *, tokens):
        from transformer_engine.pytorch import Linear, LayerNormLinear

        if self.bound or self.closed:
            raise RuntimeError("adapter can only bind once")
        if not modules or set(modules) != set(expected_shapes):
            raise ValueError("adapter requires every declared hidden matrix")
        if type(tokens) is not int or tokens <= 0 or tokens % 16:
            raise ValueError("token count must be a positive multiple of 16")
        for name, module in modules.items():
            shape = tuple(expected_shapes[name])
            norm = _has_layernorm(name)
            wanted = LayerNormLinear if norm else Linear
            bias = getattr(module, "bias", None)
            disabled_bias = bias is None or (isinstance(bias, torch.Tensor)
                and bias.numel() == 0 and not bias.requires_grad)
            if (not name.startswith("decoder.layers.")
                    or not name.endswith(("self_attention.linear_qkv", "self_attention.linear_proj",
                        "self_attention.in_proj", "self_attention.out_proj", "mlp.linear_fc1", "mlp.linear_fc2"))
                    or not isinstance(module, wanted)
                    or len(shape) != 2 or any(type(size) is not int or size <= 0 or size % 16 for size in shape)
                    or tuple(module.weight.shape) != shape or module.weight.dtype != torch.bfloat16
                    or not module.weight.requires_grad or not disabled_bias
                    or getattr(module, "use_bias", False) or getattr(module, "apply_bias", False)
                    or getattr(module, "_fp8_workspaces", {})
                    or getattr(module, "sequence_parallel", False)
                    or getattr(module, "fsdp_group", None) is not None
                    or getattr(module, "fsdp_wrapped", False)):
                raise ValueError(f"unsupported hidden module: {name}")
            if getattr(module, "wgrad_store", None) is not None and module.wgrad_store.delay_wgrad_compute():
                raise ValueError("deferred Wgrad is not supported")
        self.modules = dict(modules)
        self.shapes = {name: tuple(shape) for name, shape in expected_shapes.items()}
        self.symbols = {
            name: ("layernorm_linear" if type(module).__name__ == "LayerNormLinear" or _has_layernorm(name) else "linear")
            for name, module in modules.items()
        }
        self.tokens = tokens
        if self.backend is None:
            from .quartet2_native import Quartet2NativeBackend
            self.backend = Quartet2NativeBackend(next(iter(self.modules.values())).weight.device,
                                                 mode=self.backend_mode)
        self.bound = True
        try:
            for name, module in self.modules.items():
                for key, value in (("save_original_input", False),
                                   ("disable_parameter_transpose_cache", True)):
                    if hasattr(module, key):
                        self.policies.append((module, key, getattr(module, key)))
                        setattr(module, key, value)
                for group, mode in (("scaling_fwd", "forward"), ("scaling_bwd", "backward")):
                    self._wrap_group(module.quantizers[group], name, mode)
                self.handles.append(module.register_forward_pre_hook(lambda module, args, name=name: self._before(name)))
                self.handles.append(module.register_forward_hook(lambda module, args, output, name=name: self._after(name, output), always_call=True))
            for symbol, path in SYMBOL_MODULES.items():
                module = import_module(path)
                original = module.general_gemm

                def make_wrapper(original, symbol):
                    @wraps(original)
                    def wrapped(a, b, *args, **kwargs):
                        return self._gemm(original, symbol, a, b, args, kwargs)
                    return wrapped

                wrapper = make_wrapper(original, symbol)
                self.patches.append((module, original, wrapper))
                module.general_gemm = wrapper
            self.reset_counts()
        except BaseException:
            self.close()
            raise
        return self

    def _before(self, name):
        train = torch.is_grad_enabled()
        self.sequence += 1
        frame = {"name": name, "ticket": self.sequence, "train": train, "forward": 0,
                 "input": 0, "weight": 0, "next": "dgrad", "gradient": 0}
        self.stack.append(frame)
        if not train:
            return
        recipe = self.manager.get_fp8_recipe()
        if (self.active is not None or not self.manager.is_fp8_enabled() or type(recipe) is not self.recipe_type
                or recipe.backward_override is not None
                or any(getattr(recipe, key, None) is not False for key in
                       ("disable_rht", "disable_stochastic_rounding", "disable_2d_quantization"))
                or getattr(recipe, "row_scaled_activation", False)
                or getattr(recipe, "nvfp4_4over6", "none") != "none"):
            raise RuntimeError("expected stock NVFP4BlockScaling recipe outside the quantizer boundary")

    def _after(self, name, output):
        if not self.stack or self.stack[-1]["name"] != name:
            raise RuntimeError("unbalanced forward hooks")
        frame = self.stack.pop()
        if output is None or not frame["train"]:
            return
        if any(frame[key] != 1 for key in ("forward", "input", "weight")):
            raise RuntimeError("expected one fresh packed forward encoding per operand")
        tensor = output[0] if isinstance(output, tuple) else output
        if not isinstance(tensor, torch.Tensor) or not tensor.requires_grad:
            raise RuntimeError("expected a differentiable hidden output")
        ticket = frame["ticket"]
        self.pending[ticket] = frame

        def backward(gradient):
            self.output_handles.pop(ticket).remove()
            if (self.active is not None or gradient.dtype != torch.bfloat16
                    or _matrix_shape(gradient.shape) != (self.tokens, self.shapes[name][0])):
                raise RuntimeError("backward order or raw gradient geometry changed")
            frame["rotation"] = self.backend.rotate()
            self.active = frame
            return gradient

        self.output_handles[ticket] = tensor.register_hook(backward)

    def _encode(self, quantizer, tensor):
        if not self.bound or self.closed:
            raise RuntimeError("quantization outside bound lifetime")
        name, role = quantizer.name, quantizer.role
        record = self.active if role == "grad_output" else (self.stack[-1] if self.stack else None)
        if record is None or record["name"] != name or not record["train"]:
            raise RuntimeError("quantizer used outside its hidden training operation")
        rows, columns = self.shapes[name]
        expected = (rows, columns) if role == "weight" else (self.tokens, columns if role == "input" else rows)
        if type(tensor) not in (torch.Tensor, torch.nn.Parameter) or tensor.dtype != torch.bfloat16 or _matrix_shape(tensor.shape) != expected:
            raise RuntimeError("quantization input geometry or dtype changed")
        matrix = tensor.reshape(expected).contiguous()
        with torch.no_grad():
            if role == "grad_output":
                if record["gradient"] or record["next"] != "dgrad":
                    raise RuntimeError("raw gradient must be encoded once before Dgrad")
                payloads = (self.backend.quantize_gradient(matrix, record["rotation"], transpose=False),
                            self.backend.quantize_gradient(matrix, record["rotation"], transpose=True))
                record["gradient"] += 1
            else:
                payloads = (self._forward_payload(name, role, matrix),)
                record[role] += 1
        return self.carrier_type(self, name, record["ticket"], role, tensor.shape, payloads)

    def _forward_payload(self, name, role, matrix):
        return self.backend.quantize_forward(matrix)

    def _saved_operand(self, payload, rotation):
        return self.backend.requantize(payload, rotation)

    def _native(self, payload, orientation):
        rows, columns = map(int, payload.original_shape)
        padded_rows, padded_columns = map(int, payload.padded_shape)
        if (min(rows, columns) <= 0 or padded_rows != (rows + 127) // 128 * 128
                or padded_columns != (columns + 127) // 128 * 128
                or payload.data.dtype != torch.uint8 or tuple(payload.data.shape) != (padded_rows, padded_columns // 2)
                or not payload.data.is_contiguous()
                or payload.scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
                or payload.scales.numel() != padded_rows * padded_columns // 16
                or not payload.scales.is_contiguous() or payload.tensor_scale.dtype != torch.float32
                or payload.tensor_scale.numel() != 1
                or payload.scales.device != payload.data.device or payload.tensor_scale.device != payload.data.device):
            raise RuntimeError("encoder returned invalid packed NVFP4 metadata")
        fields = dict(rowwise_data=None, rowwise_scale_inv=None, amax_rowwise=None,
                      columnwise_data=None, columnwise_scale_inv=None, amax_columnwise=None)
        fields[orientation + "_data"] = payload.data[:rows]
        fields[orientation + "_scale_inv"] = payload.scales.view(torch.uint8).reshape(padded_rows, padded_columns // 16)
        fields["amax_" + orientation] = (payload.tensor_scale * 2688.).reshape(1)
        return self.storage_type(**fields, fp4_dtype=self.fp4_dtype, quantizer=None,
            with_gemm_swizzled_scales=True, fake_dtype=torch.bfloat16,
            row_scaled_nvfp4=False, nvfp4_use_4over6=False, nvfp4_e4m3_max=448)

    def _gemm(self, original, symbol, a, b, args, kwargs):
        selected = isinstance(a, self.carrier_type) or isinstance(b, self.carrier_type)
        if not selected:
            if self.active is not None or (self.stack and self.stack[-1]["train"]):
                raise RuntimeError("hidden GEMM bypassed packed operands")
            return original(a, b, *args, **kwargs)
        layout, grad = kwargs.get("layout", "TN"), bool(kwargs.get("grad", False))
        record = self.active if grad else (self.stack[-1] if self.stack else None)
        phase = "dgrad" if grad and layout == "NN" else "wgrad" if grad and layout == "NT" else "forward" if not grad and layout == "TN" else None
        if record is None or phase is None or any(not isinstance(value, self.carrier_type)
                or value.owner is not self or value.name != record["name"] or value.ticket != record["ticket"] for value in (a, b)):
            raise RuntimeError("GEMM operand ownership/order changed")
        name = record["name"]
        roles = ("weight", "input") if phase == "forward" else ("weight", "grad_output") if phase == "dgrad" else ("input", "grad_output")
        if (symbol != self.symbols[name] or (a.role, b.role) != roles
                or (grad and record["next"] != phase)
                or any(kwargs.get(key) is not None for key in ("ub", "ub_type", "extra_output", "quantization_params", "bias"))
                or kwargs.get("bulk_overlap", False) or args):
            raise RuntimeError("unsupported TE GEMM contract")
        rows, columns = self.shapes[name]
        if phase == "wgrad":
            out = kwargs.get("out")
            main_grad = getattr(self.modules[name].weight, "main_grad", None)
            if (not isinstance(out, torch.Tensor) or out.dtype != torch.float32
                    or tuple(out.shape) != (rows, columns) or kwargs.get("out_dtype") != torch.float32
                    or type(kwargs.get("accumulate")) is not bool
                    or not isinstance(main_grad, torch.Tensor) or out.data_ptr() != main_grad.data_ptr()):
                raise RuntimeError("expected direct FP32 main_grad accumulation in Wgrad")
        elif kwargs.get("out") is not None or kwargs.get("out_dtype") != torch.bfloat16:
            raise RuntimeError("expected BF16 forward/Dgrad output")
        with torch.no_grad():
            if phase == "forward":
                pa, pb, orientations = a.payloads[0], b.payloads[0], ("rowwise", "rowwise")
            else:
                if record["gradient"] != 1:
                    raise RuntimeError("backward gradient was not encoded")
                pa = self._saved_operand(a.payloads[0], record["rotation"])
                pb = b.payloads[0 if phase == "dgrad" else 1]
                orientations = ("columnwise", "rowwise" if phase == "dgrad" else "columnwise")
            expected_physical = ((rows, columns), (self.tokens, columns)) if phase == "forward" else (
                ((columns, rows), (self.tokens, rows)) if phase == "dgrad" else
                ((columns, self.tokens), (rows, self.tokens)))
            if (tuple(pa.original_shape), tuple(pb.original_shape)) != expected_physical:
                raise RuntimeError("encoder changed the original operand shapes")
            if pa.padded_shape[1] != pb.padded_shape[1]:
                raise RuntimeError("operands have different padded contraction sizes")
            native_a, native_b = self._native(pa, orientations[0]), self._native(pb, orientations[1])
        result = original(native_a, native_b, **kwargs)
        expected_output = (self.tokens, rows if phase == "forward" else columns) if phase != "wgrad" else (rows, columns)
        if phase != "wgrad" and (not isinstance(result[0], torch.Tensor) or tuple(result[0].shape) != expected_output or result[0].dtype != torch.bfloat16):
            raise RuntimeError("TE GEMM output shape/dtype changed")
        if phase == "wgrad":
            if result[0] is not None and (not isinstance(result[0], torch.Tensor)
                    or result[0].data_ptr() != out.data_ptr() or result[0].dtype != torch.float32):
                raise RuntimeError("TE Wgrad did not write to the provided FP32 buffer")
            self.accumulation[str(kwargs["accumulate"]).lower()] += 1
        self.counts[name][phase] += 1
        if self.proof_enabled:
            packed = not isinstance(native_a, torch.Tensor)
            receipt = {"layout": layout, "source_shapes": [list(_matrix_shape(a.shape)), list(_matrix_shape(b.shape))],
                       "physical_shapes": [[p.original_shape[0], (p.padded_shape if packed else p.original_shape)[1]]
                                           for p in (pa, pb)],
                       "output_shape": list(expected_output), "output_dtype": str(kwargs["out_dtype"]),
                       "packed_dtype": "torch.uint8" if packed else "torch.bfloat16",
                       "native_fp4": packed, "swizzled_scales": packed,
                       "direct_main_grad": phase == "wgrad", "output_crop": False}
            key = (name, phase)
            if key in self.receipts and self.receipts[key] != receipt:
                raise RuntimeError("TE GEMM geometry changed within the update")
            self.receipts[key] = receipt
        if phase == "forward":
            record["forward"] += 1
        elif phase == "dgrad":
            record["next"] = "wgrad"
        else:
            del self.pending[record["ticket"]]
            self.active = None
        if self.observer is not None:
            self.observer(symbol, native_a, native_b, kwargs)
        return result

    def _idle(self):
        if self.stack or self.active is not None or self.pending or self.output_handles:
            raise RuntimeError("adapter has incomplete forward/backward work")

    def set_proof_enabled(self, enabled):
        self._idle()
        if type(enabled) is not bool:
            raise ValueError("proof selection must be boolean")
        self.proof_enabled = enabled

    def reset_counts(self):
        self._idle()
        self.counts = {name: Counter(forward=0, dgrad=0, wgrad=0) for name in self.modules}
        self.receipts = {}
        self.accumulation = Counter()

    def evidence(self):
        self._idle()
        return {"contract_id": self.settings["id"], "backend": self.backend_mode,
                "hidden_projection_matrices": len(self.modules), "fprop_calls": sum(c["forward"] for c in self.counts.values()),
                "dgrad_calls": sum(c["dgrad"] for c in self.counts.values()),
                "wgrad_calls": sum(c["wgrad"] for c in self.counts.values()),
                "module_calls": {name: {"fprop" if key == "forward" else key: count for key, count in value.items()} for name, value in sorted(self.counts.items())},
                "native_gemms": {name: {"fprop" if phase == "forward" else phase: self.receipts[(name, phase)] for phase in ("forward", "dgrad", "wgrad")
                    if (name, phase) in self.receipts} for name in sorted(self.modules)}}

    def precision_proof(self, expected_calls_per_module=32):
        if not self.bound or self.closed or not self.modules:
            raise RuntimeError("precision proof requires an active bound adapter")
        if not self.proof_enabled:
            raise RuntimeError("precision proof was disabled for this update")
        execution = self.evidence()
        expected = dict(fprop=expected_calls_per_module, dgrad=expected_calls_per_module, wgrad=expected_calls_per_module)
        if (type(expected_calls_per_module) is not int or expected_calls_per_module <= 0
                or any(calls != expected for calls in execution["module_calls"].values())
                or any(set(receipts) != set(expected) for receipts in execution["native_gemms"].values())
                or sum(self.accumulation.values()) != len(self.modules) * expected_calls_per_module):
            raise RuntimeError("precision proof requires complete matched GEMM coverage")
        return {"schema_version": 1, "passed": True, "precision": "nvfp4", "contract_id": self.settings["id"],
                "expected_hidden_matrices": len(self.modules), "hidden_projection_matrices": len(self.modules), "microbatches": expected_calls_per_module,
                "phase_counts": {phase: execution[phase + "_calls"] for phase in expected},
                "direct_fp32_accumulation_calls": dict(self.accumulation), "execution": execution}

    def add_observer(self, observer):
        if not self.bound or self.observer is not None:
            raise RuntimeError("requires a bound unobserved adapter")
        self.observer = observer

    def remove_observer(self, observer):
        if self.observer is not observer:
            raise RuntimeError("observer ownership changed")
        self.observer = None

    def close(self):
        if self.closed:
            return
        self.closed = True
        changed = self.state_type.make_quantizers is not self.factory
        if not changed:
            self.state_type.make_quantizers = self.original_factory
        for module, original, wrapper in reversed(self.patches):
            changed |= module.general_gemm is not wrapper
            if module.general_gemm is wrapper:
                module.general_gemm = original
        for handle in self.handles + list(self.output_handles.values()):
            handle.remove()
        for module in self.modules.values():
            for group in getattr(module, "quantizers", {}).values():
                for index, quantizer in enumerate(group):
                    if isinstance(quantizer, self.wrapper_type) and quantizer.owner is self:
                        source = quantizer.source
                        source.set_usage(rowwise=quantizer.rowwise_usage, columnwise=quantizer.columnwise_usage)
                        source.internal, source.optimize_for_gemm = quantizer.internal, quantizer.optimize_for_gemm
                        group[index] = source
        for module, key, value in reversed(self.policies):
            setattr(module, key, value)
        self.handles.clear()
        self.output_handles.clear()
        self.pending.clear()
        self.stack.clear()
        self.active = self.observer = None
        if changed:
            raise RuntimeError("scoped TE hooks changed while active")


@contextmanager
def quartet2_runtime(enabled=False, *, backend="optimized"):
    adapter = Quartet2Adapter(backend=backend) if enabled else None
    try:
        yield adapter
    finally:
        if adapter is not None:
            adapter.close()
