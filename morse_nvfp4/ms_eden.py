"""Stock Transformer Engine NVFP4 forward paired with custom backward encoders (used for NVIDIA-forward ablation)."""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from importlib import import_module

import torch

from .quartet2 import Quartet2Adapter, SYMBOL_MODULES, _has_layernorm, _matrix_shape


RECIPE_ID = "stock-forward-custom-backward-v1"


def recipe_settings():
    from .quartet2_native import recipe_settings as backward_settings
    return {**backward_settings(), "id": RECIPE_ID, "recipe_id": RECIPE_ID,
            "forward": "stock_transformer_engine_nvfp4_unmodified",
            "forward_weight_cache": "stock_native_policy_unmodified",
            "forward_weight_scaling": "stock_16x16",
            "backward_source": "saved_forward_rowwise_nvfp4_weights_and_activations",
            "backward_decode": "native_te_dequantize_to_bfloat16_before_custom_backward",
            "saved_forward_storage": "detached_rowwise_aliases_native_save_restore_with_autograd_version_checks"}


class _KeepStockForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, owner, frame, *tensors):
        ctx.owner, ctx.frame, ctx.count = owner, frame, len(tensors)
        ctx.save_for_backward(*tensors)
        return output

    @staticmethod
    def backward(ctx, gradient):
        remainder = list(ctx.saved_tensors)
        for role in ("weight", "input"):
            remainder = ctx.frame["saved_" + role].restore_from_saved(remainder)
        if remainder:
            raise RuntimeError("saved forward storage did not restore exactly")
        ctx.owner._start_backward(ctx.frame, gradient)
        return (gradient, None, None, *([None] * ctx.count))


class MsEdenAdapter(Quartet2Adapter):
    def __init__(self, *, backend="optimized"):
        super().__init__(backend=backend)
        self.settings = recipe_settings()

    def bind(self, context, *, model_name="qwen3.5-0.8b"):
        try:
            return super().bind(context, model_name=model_name)
        except BaseException:
            self.close()
            raise

    def _wrap_group(self, quantizers, name, mode, roles=None):
        if mode == "forward":
            for index, source in enumerate(quantizers[:2]):
                if source is not None and type(source) is not self.native_quantizer:
                    raise RuntimeError("stock-forward adapter requires unchanged native forward quantizers")
            return
        if mode != "backward":
            raise RuntimeError("unexpected quantizer mode")
        super()._wrap_group(quantizers, name, mode, roles)

    def bind_modules(self, modules, expected_shapes, *, tokens):
        from transformer_engine.pytorch import Linear, LayerNormLinear
        try:
            if self.bound or self.closed:
                raise RuntimeError("adapter can only bind once")
            if not modules or set(modules) != set(expected_shapes):
                raise ValueError("adapter requires every declared hidden matrix")
            if type(tokens) is not int or tokens <= 0 or tokens % 16:
                raise ValueError("token count must be a positive multiple of 16")
            for name, module in modules.items():
                shape, norm = tuple(expected_shapes[name]), _has_layernorm(name)
                bias = getattr(module, "bias", None)
                disabled_bias = bias is None or (isinstance(bias, torch.Tensor)
                    and bias.numel() == 0 and not bias.requires_grad)
                if (not name.startswith("decoder.layers.")
                        or not name.endswith(("self_attention.linear_qkv", "self_attention.linear_proj",
                            "self_attention.in_proj", "self_attention.out_proj", "mlp.linear_fc1", "mlp.linear_fc2"))
                        or not isinstance(module, LayerNormLinear if norm else Linear)
                        or len(shape) != 2 or any(type(size) is not int or size <= 0 or size % 16 for size in shape)
                        or tuple(module.weight.shape) != shape or module.weight.dtype != torch.bfloat16
                        or not module.weight.requires_grad or not disabled_bias
                        or getattr(module, "use_bias", False) or getattr(module, "apply_bias", False)
                        or getattr(module, "sequence_parallel", False)
                        or getattr(module, "fsdp_group", None) is not None
                        or getattr(module, "fsdp_wrapped", False)):
                    raise ValueError(f"unsupported hidden module: {name}")
                if getattr(module, "wgrad_store", None) is not None and module.wgrad_store.delay_wgrad_compute():
                    raise ValueError("deferred Wgrad is not supported")
            self.modules, self.shapes = dict(modules), {name: tuple(shape) for name, shape in expected_shapes.items()}
            self.symbols = {name: "layernorm_linear" if _has_layernorm(name) else "linear" for name in modules}
            self.tokens = tokens
            if self.backend is None:
                from .quartet2_native import Quartet2NativeBackend
                self.backend = Quartet2NativeBackend(next(iter(modules.values())).weight.device,
                                                     mode=self.backend_mode)
            self.bound = True
            for name, module in self.modules.items():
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
            return self
        except BaseException:
            self.close()
            raise

    def _capture_rowwise(self, tensor, expected):
        if not isinstance(tensor, self.storage_type) or _matrix_shape(tensor.shape) != expected:
            raise RuntimeError("forward operand is not the expected native NVFP4 storage")
        metadata = tensor.get_metadata()
        data, scales, amax = (metadata[key] for key in ("rowwise_data", "rowwise_scale_inv", "amax_rowwise"))
        if (not isinstance(data, torch.Tensor) or data.dtype != torch.uint8
                or data.numel() != expected[0] * expected[1] // 2
                or not isinstance(scales, torch.Tensor) or scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
                or not isinstance(amax, torch.Tensor) or amax.dtype != torch.float32 or amax.numel() != 1
                or metadata["fp4_dtype"] != self.fp4_dtype
                or metadata.get("row_scaled_nvfp4", False) or metadata.get("nvfp4_use_4over6", False)
                or metadata.get("nvfp4_e4m3_max", 448) != 448
                or type(metadata["with_gemm_swizzled_scales"]) is not bool):
            raise RuntimeError("expected stock rowwise NVFP4 metadata and scalar amax")
        return self.storage_type(rowwise_data=data.detach(), rowwise_scale_inv=scales.detach(),
            amax_rowwise=amax.detach(), columnwise_data=None, columnwise_scale_inv=None,
            amax_columnwise=None, fp4_dtype=metadata["fp4_dtype"], quantizer=None,
            with_gemm_swizzled_scales=metadata["with_gemm_swizzled_scales"],
            fake_dtype=torch.bfloat16, row_scaled_nvfp4=False, nvfp4_use_4over6=False,
            nvfp4_e4m3_max=448)

    def _after(self, name, output):
        if not self.stack or self.stack[-1]["name"] != name:
            raise RuntimeError("unbalanced forward hooks")
        frame = self.stack.pop()
        if output is None or not frame["train"]:
            return
        if any(frame[key] != 1 for key in ("forward", "input", "weight")):
            raise RuntimeError("did not capture both actual stock forward operands")
        tensor = output[0] if isinstance(output, tuple) else output
        if not isinstance(tensor, torch.Tensor) or not tensor.requires_grad:
            raise RuntimeError("expected a differentiable hidden output")
        saved = []
        for role in ("weight", "input"):
            tensors, shell = frame["saved_" + role].prepare_for_saving()
            saved.extend(tensors)
            frame["saved_" + role] = shell
        self.pending[frame["ticket"]] = frame
        try:
            result = _KeepStockForward.apply(tensor, self, frame, *saved)
        except BaseException:
            del self.pending[frame["ticket"]]
            raise
        return (result, *output[1:]) if isinstance(output, tuple) else result

    def _start_backward(self, frame, gradient):
        name = frame["name"]
        if (self.closed or self.active is not None or self.pending.get(frame["ticket"]) is not frame
                or frame["next"] != "dgrad" or gradient.dtype != torch.bfloat16
                or _matrix_shape(gradient.shape) != (self.tokens, self.shapes[name][0])):
            raise RuntimeError("backward order or raw gradient changed")
        frame["rotation"] = self.backend.rotate()
        self.active = frame

    def _encode(self, quantizer, tensor):
        if quantizer.role != "grad_output":
            raise RuntimeError("stock-forward adapter must never encode a forward operand")
        return super()._encode(quantizer, tensor)

    def _decode_saved(self, record, role):
        expected = self.shapes[record["name"]] if role == "weight" else (self.tokens, self.shapes[record["name"]][1])
        saved = record["saved_" + role]
        if _matrix_shape(saved.shape) != expected:
            raise RuntimeError("saved forward geometry changed")
        decoded = saved.dequantize(dtype=torch.bfloat16)
        if decoded.dtype != torch.bfloat16 or _matrix_shape(decoded.shape) != expected:
            raise RuntimeError("native forward decode changed dtype/shape")
        return decoded.reshape(expected).contiguous()

    def _encode_saved(self, decoded, rotation):
        return self.backend.quantize_gradient(decoded, rotation, transpose=True)

    def _gemm(self, original, symbol, a, b, args, kwargs):
        record = self.active if kwargs.get("grad", False) else (self.stack[-1] if self.stack else None)
        if record is None or not record["train"]:
            if isinstance(a, self.carrier_type) or isinstance(b, self.carrier_type):
                raise RuntimeError("carrier escaped its backward operation")
            return original(a, b, *args, **kwargs)
        name = record["name"]
        layout, grad = kwargs.get("layout", "TN"), bool(kwargs.get("grad", False))
        phase = "dgrad" if grad and layout == "NN" else "wgrad" if grad and layout == "NT" else "forward" if not grad and layout == "TN" else None
        if (phase is None or symbol != self.symbols[name] or args
                or any(kwargs.get(key) is not None for key in ("ub", "ub_type", "extra_output", "quantization_params", "bias"))
                or kwargs.get("bulk_overlap", False)):
            raise RuntimeError("unsupported TE GEMM contract")
        rows, columns = self.shapes[name]
        if phase == "forward":
            if record["forward"] or kwargs.get("out") is not None or kwargs.get("out_dtype") != torch.bfloat16:
                raise RuntimeError("stock forward GEMM contract changed")
            for role, value, shape in (("weight", a, (rows, columns)), ("input", b, (self.tokens, columns))):
                record["saved_" + role] = self._capture_rowwise(value, shape)
                record[role] += 1
            result = original(a, b, *args, **kwargs)
            native_a, native_b = a, b
            expected_output = tuple(b.shape[:-1]) + (rows,)
            receipt = {"layout": layout, "source_shapes": [list(_matrix_shape(a.shape)), list(_matrix_shape(b.shape))],
                       "output_shape": list(expected_output), "output_dtype": "torch.bfloat16",
                       "native_fp4": True, "stock_forward": True, "original_operands": True,
                       "saved_source": "actual_rowwise_data_scales_amax",
                       "scale_swizzles": [a._with_gemm_swizzled_scales, b._with_gemm_swizzled_scales]}
        else:
            role = "weight" if phase == "dgrad" else "input"
            if (record["next"] != phase or record["gradient"] != 1
                    or not isinstance(b, self.carrier_type) or b.owner is not self or b.name != name
                    or b.ticket != record["ticket"] or b.role != "grad_output"
                    or _matrix_shape(a.shape) != ((rows, columns) if phase == "dgrad" else (self.tokens, columns))):
                raise RuntimeError("backward operand ownership/order changed")
            out = kwargs.get("out")
            if phase == "wgrad":
                main_grad = getattr(self.modules[name].weight, "main_grad", None)
                if (not isinstance(out, torch.Tensor) or out.dtype != torch.float32
                        or tuple(out.shape) != (rows, columns) or kwargs.get("out_dtype") != torch.float32
                        or type(kwargs.get("accumulate")) is not bool
                        or not isinstance(main_grad, torch.Tensor) or out.data_ptr() != main_grad.data_ptr()):
                    raise RuntimeError("expected direct FP32 main_grad accumulation in Wgrad")
            elif out is not None or kwargs.get("out_dtype") != torch.bfloat16:
                raise RuntimeError("expected BF16 Dgrad output")
            with torch.no_grad():
                pa = self._encode_saved(self._decode_saved(record, role), record["rotation"])
                pb = b.payloads[0 if phase == "dgrad" else 1]
                expected_physical = ((columns, rows), (self.tokens, rows)) if phase == "dgrad" else ((columns, self.tokens), (rows, self.tokens))
                if ((tuple(pa.original_shape), tuple(pb.original_shape)) != expected_physical
                        or pa.padded_shape[1] != pb.padded_shape[1]):
                    raise RuntimeError("encoded operand geometry changed")
                native_a = self._native(pa, "columnwise")
                native_b = self._native(pb, "rowwise" if phase == "dgrad" else "columnwise")
            result = original(native_a, native_b, **kwargs)
            expected_output = (self.tokens, columns) if phase == "dgrad" else (rows, columns)
            receipt = {"layout": layout, "source_shapes": [list(_matrix_shape(a.shape)), list(_matrix_shape(b.shape))],
                       "physical_shapes": [[pa.original_shape[0], pa.padded_shape[1]], [pb.original_shape[0], pb.padded_shape[1]]],
                       "output_shape": list(expected_output), "output_dtype": str(kwargs["out_dtype"]),
                       "packed_dtype": "torch.uint8", "native_fp4": True, "swizzled_scales": True,
                       "direct_main_grad": phase == "wgrad", "output_crop": False,
                       "counterpart_source": "saved_stock_forward_rowwise_native_bf16_decode"}
        if phase != "wgrad":
            if not isinstance(result[0], torch.Tensor) or tuple(result[0].shape) != expected_output or result[0].dtype != torch.bfloat16:
                raise RuntimeError("TE GEMM output shape/dtype changed")
        else:
            if result[0] is not None and (not isinstance(result[0], torch.Tensor)
                    or result[0].data_ptr() != out.data_ptr() or result[0].dtype != torch.float32):
                raise RuntimeError("TE Wgrad did not write to the provided FP32 buffer")
            self.accumulation[str(kwargs["accumulate"]).lower()] += 1
        self.counts[name][phase] += 1
        if self.proof_enabled:
            key = (name, phase)
            if key in self.receipts and self.receipts[key] != receipt:
                raise RuntimeError("TE GEMM geometry changed within the update")
            self.receipts[key] = receipt
        if phase == "forward":
            record["forward"] += 1
        elif phase == "dgrad":
            record["next"] = "wgrad"
            del record["saved_weight"]
        else:
            del record["saved_input"]
            del record["rotation"]
            record["next"] = "done"
            del self.pending[record["ticket"]]
            self.active = None
        if self.observer is not None:
            self.observer(symbol, native_a, native_b, kwargs)
        return result


@contextmanager
def ms_eden_runtime(enabled=False, *, backend="optimized"):
    adapter = MsEdenAdapter(backend=backend) if enabled else None
    try:
        yield adapter
    finally:
        if adapter is not None:
            adapter.close()
