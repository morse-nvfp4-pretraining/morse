"""Scoped NVFP4 encoder ablation adapter (Morse, Quartet II, Mosaic, BF16 forward, stock TE forward, QUASAR).

Owns packed storage, TE F/D/W GEMMs, and FP32 main_grad accumulation while allowing independent
selection of forward and backward encoders, per-update weight caching, and lag-one QUASAR weight fitting.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path

import torch

from .ablation_protocol import (
    ALGORITHM_ID,
    MORSE_BACKWARD,
    MORSE_FORWARD_RULES,
    validate_checkpoint,
    validate_selection,
)
from .evidence import atomic_json, canonical, fingerprint
from .ms_eden import MsEdenAdapter, recipe_settings as ms_eden_recipe_settings
from .quartet2 import Quartet2Adapter
from .quartet2_native import NativePayload, padded_shape

BETA, SAMPLE_ROWS, BLOCK_SIZE = .95, 64, 16


@dataclass(frozen=True)
class Bf16Payload(NativePayload):
    """BF16 forward operand passed directly to TE BF16 forward GEMMs and quantized in backward."""


def bf16_payload(matrix):
    empty = matrix.new_empty((0,), dtype=torch.uint8)
    return Bf16Payload(matrix, empty, matrix.new_empty((0,), dtype=torch.float32), tuple(matrix.shape),
                       padded_shape(tuple(matrix.shape)))


def sampled_rows(value, count=SAMPLE_ROWS, *, micro_batch_size=None):
    """Deterministic sequence-balanced row subset for QUASAR input second-moment estimation."""
    if value.ndim not in (2, 3) or value.dtype != torch.bfloat16:
        raise ValueError("moments require 2D/3D BF16 quantizer input")
    rows = value.numel() // value.shape[-1]
    count = min(count, rows)
    if count <= 0:
        raise ValueError("moment input has no token rows")
    sample = torch.arange(count, device=value.device)
    if value.ndim == 3:
        time = sample * value.shape[0] // count
        batch = sample % value.shape[1]
        return value.detach()[time, batch].float()
    if micro_batch_size is not None:
        if type(micro_batch_size) is not int or micro_batch_size <= 0 or rows % micro_batch_size:
            raise ValueError("flattened moment rows must contain complete sequences")
        indices = ((sample * (rows // micro_batch_size) // count) * micro_batch_size
                   + sample % micro_batch_size)
        return value.detach().index_select(0, indices).float()
    return value.detach().index_select(0, sample * rows // count).float()


def _world():
    return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1


def _rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sidecar(directory, step, rank):
    directory = Path(directory)
    if (directory / f"rank-{rank:04d}").is_dir():
        directory = directory / f"rank-{rank:04d}"
    return directory / f"ablation-{step:07d}-rank-{rank:04d}.pt"


class Quartet2AblationAdapter(Quartet2Adapter):
    def __init__(self, *, weight_fit="stock", backward="both_eden",
                 backend="optimized", fitter=None, forward="four_six", weight_cache="per_forward"):
        self.selection = validate_selection(weight_fit, backward, forward, weight_cache)
        self.weight_fit, self.backward = weight_fit, backward
        self.forward, self.weight_cache = forward, weight_cache
        self.forward_cache, self.forward_calls = {}, Counter()
        self.fitter = fitter
        self.backward_morse_runtime = None
        self.storage_fields = None
        self.weight_storages = {}
        self.moments, self.statistics = {}, {}
        self.fit_calls, self.last_counts = Counter(), {}
        self.fitted_cache = {}
        self.update_active, self.step = False, 0
        self.start_step, self.completed_updates, self.moments_initialized = 0, 0, False
        self.expected_calls, self.rank, self.directory = 1, _rank(), None
        self.micro_batch_size = 1
        self.data_parallel_size = _world()
        super().__init__(backend=backend)
        self.settings = {**self.settings, "parent_contract_id": self.settings["id"],
                         "id": ALGORITHM_ID, "ablation": dict(self.selection)}

    def bind(self, context, *, model_name="qwen3.5-0.8b", rank=None,
             directory=None, resume_from=None, expected_step=0):
        cfg = context.state.cfg
        self.data_parallel_size = int(cfg.data_parallel_size)
        batch, micro = int(cfg.train.global_batch_size), int(cfg.train.micro_batch_size)
        self.micro_batch_size = micro
        if batch % (self.data_parallel_size * micro):
            raise ValueError("ablation adapter requires complete gradient accumulation")
        self.expected_calls = batch // (self.data_parallel_size * micro)
        self.rank = _rank() if rank is None else rank
        self.directory = Path(directory) if directory is not None else None
        super().bind(context, model_name=model_name)
        if resume_from is not None:
            self.restore_checkpoint(resume_from, expected_step)
        elif expected_step != 0:
            raise ValueError("nonzero start step requires state restoration")
        return self

    def bind_modules(self, modules, expected_shapes, *, tokens):
        if self.backend is None and self.backward == "gradient_eden":
            from .quartet2_backward import GradientEdenBackend
            self.backend = GradientEdenBackend(next(iter(modules.values())).weight.device,
                                               mode=self.backend_mode)
        super().bind_modules(modules, expected_shapes, tokens=tokens)
        return self._configure(modules, tokens)

    def _configure(self, modules, tokens):
        try:
            if self.weight_fit == "quasar":
                if self.fitter is None:
                    from .quartet2_quasar import QuasarFitter
                    self.fitter = QuasarFitter()
                for name, module in self.modules.items():
                    self.moments[name] = torch.zeros(self.shapes[name][1], dtype=torch.float32,
                                                     device=module.weight.device)
            self.config = {"algorithm": ALGORITHM_ID, **self.selection, "beta": BETA,
                "sample_rows": SAMPLE_ROWS, "block_size": BLOCK_SIZE,
                "data_parallel_size": self.data_parallel_size,
                "rank": self.rank, "microbatch_tokens": tokens,
                "micro_batch_size": self.micro_batch_size,
                "expected_calls": self.expected_calls,
                "shapes": {name: list(shape) for name, shape in sorted(self.shapes.items())}}
            if "forward" in self.selection or "weight_cache" in self.selection:
                from .morse import forward_settings
                self.config["forward_encoder"] = (
                    {"encoder": "none", "gemm": "native TE BF16", "saved_operands": "BF16, encoded directly by the backward"}
                    if self.forward == "bf16" else forward_settings(MORSE_FORWARD_RULES[self.forward])
                    if self.forward in MORSE_FORWARD_RULES else
                    {"encoder": "stock TE NVFP4 (NVFP4BlockScaling defaults)", "gemm": "native TE NVFP4",
                     "saved_operands": "TE rowwise NVFP4 storage decoded to BF16 before backward"}
                    if self.forward == "stock" else {"encoder": "Four Over Six"})
                self.config["forward_weight_encodes"] = (
                    "one per matrix per update" if self.weight_cache == "per_update"
                    else "TE weight caching" if self.forward == "stock" else "one per forward")
            if self.weight_fit == "quasar":
                self.config["quasar"] = self.fitter.settings()
        except BaseException:
            self.close()
            raise
        return self

    def set_initial_step(self, step):
        """Anchor a fresh ablation branch at an existing checkpoint step (e.g. after BF16/MXFP8 warm-up)."""
        self.snapshot()
        if type(step) is not int or step < 0 or self.completed_updates or self.step != self.start_step:
            raise ValueError("fresh branch step cannot replace accepted history")
        self.start_step = self.step = step

    def begin_update(self, context=None):
        self._idle()
        if not self.bound or self.closed or self.update_active or self.statistics:
            raise RuntimeError("ablation update is not at an accepted boundary")
        self.fit_calls.clear()
        self.fitted_cache.clear()
        self.forward_cache.clear()
        self.weight_storages.clear()
        self.forward_calls.clear()
        self.update_active = True

    def _forward_payload(self, name, role, matrix):
        if self.forward == "bf16":
            self.forward_calls["bf16"] += 1
            return bf16_payload(matrix)
        cached = self.forward_cache.get(name) if role == "weight" and self.weight_cache == "per_update" else None
        if cached is not None:
            if cached[0] != self.modules[name].weight._version:
                raise RuntimeError("weight changed during gradient accumulation")
            self.forward_calls["weight_reused"] += 1
            return cached[1]
        if self.forward in MORSE_FORWARD_RULES:
            from .morse import forward
            payload = forward(self.backend, matrix, rule=MORSE_FORWARD_RULES[self.forward])
        else:
            payload = super()._forward_payload(name, role, matrix)
        self.forward_calls[role] += 1
        if role == "weight" and self.weight_cache == "per_update":
            self.forward_cache[name] = (self.modules[name].weight._version, payload)
            self.weight_storages[id(payload)] = None
        return payload

    def _native(self, payload, orientation):
        if isinstance(payload, Bf16Payload):
            return payload.data
        if getattr(payload, "amax", None) is None:
            return super()._native(payload, orientation)
        if payload.transposed != (orientation == "columnwise"):
            raise RuntimeError("Morse payload orientation differs from its GEMM usage")
        key = id(payload)
        storage = self.weight_storages.get(key)
        if storage is None:
            from .morse_grouped_cuda import dense_storage, storage_fields
            if self.storage_fields is None:
                self.storage_fields = storage_fields(self.storage_type, self.fp4_dtype, row_scaled_nvfp4=False,
                                                     nvfp4_use_4over6=False, nvfp4_e4m3_max=448)
            storage = dense_storage(self.storage_type, self.storage_fields, payload)
            if key in self.weight_storages:
                self.weight_storages[key] = storage
        return storage

    def _saved_operand(self, payload, rotation):
        if isinstance(payload, Bf16Payload):
            return self.backend.quantize_saved(payload.data, rotation)
        return super()._saved_operand(payload, rotation)

    def _before(self, name):
        if not self.modules[name].training:
            self.sequence += 1
            self.stack.append({"name": name, "ticket": self.sequence, "train": False})
            return
        return super()._before(name)

    @torch.no_grad()
    def _observe(self, name, tensor):
        selected = sampled_rows(tensor, micro_batch_size=self.micro_batch_size)
        moment = selected.square().sum(0)
        if name not in self.statistics:
            self.statistics[name] = [moment, selected.shape[0], 1]
        else:
            self.statistics[name][0].add_(moment)
            self.statistics[name][1] += selected.shape[0]
            self.statistics[name][2] += 1

    def _encode(self, quantizer, tensor):
        if not self.update_active:
            raise RuntimeError("ablation encoding outside an accepted update")
        result = super()._encode(quantizer, tensor)
        if quantizer.role == "input" and self.moments:
            self._observe(quantizer.name, tensor)
        elif quantizer.role == "weight" and self.weight_fit != "stock":
            incumbent = result.payloads[0]
            version = self.modules[quantizer.name].weight._version
            cached = self.fitted_cache.get(quantizer.name)
            if cached is None:
                with torch.no_grad():
                    fitted = self.fitter.encode(tensor, incumbent, self.moments.get(quantizer.name))
                self.fitted_cache[quantizer.name] = (version, fitted)
            else:
                if cached[0] != version:
                    raise RuntimeError("weight changed during gradient accumulation")
                fitted = replace(cached[1], tensor_scale=incumbent.tensor_scale)
            if (fitted.original_shape != incumbent.original_shape
                    or fitted.padded_shape != incumbent.padded_shape
                    or fitted.tensor_scale is not incumbent.tensor_scale
                    or fitted.data.shape != incumbent.data.shape
                    or fitted.data.dtype != incumbent.data.dtype
                    or fitted.scales.shape != incumbent.scales.shape
                    or fitted.scales.dtype != incumbent.scales.dtype
                    or fitted.data.device != incumbent.data.device
                    or fitted.scales.device != incumbent.scales.device):
                raise RuntimeError("weight fitting changed packed payload metadata")
            result.payloads = (fitted,)
            self.fit_calls[quantizer.name] += 1
        return result

    @torch.no_grad()
    def end_update(self, context=None, *, step=None, skipped=False):
        self._idle()
        if not self.update_active:
            raise RuntimeError("ablation adapter has no active update")
        if context is not None:
            skipped = bool(context.skipped_iter)
            step = int(context.state.train_state.step) + 1
        step = self.step + 1 if step is None else step
        if skipped or type(step) is not int or step != self.step + 1:
            raise RuntimeError("ablation adapter refuses a skipped or out-of-order update")
        names = sorted(self.modules)
        fit_okay = (not self.fit_calls if self.weight_fit == "stock" else
                    set(self.fit_calls) == set(names) and all(
                        self.fit_calls[name] == self.expected_calls for name in names))
        if self.moments:
            pieces, okay = [], bool(fit_okay)
            sample_count = min(SAMPLE_ROWS, self.tokens)
            for name in names:
                value, count, calls = self.statistics.get(name, (torch.zeros_like(self.moments[name]), 0, 0))
                okay &= count == sample_count * self.expected_calls and calls == self.expected_calls
                pieces.extend((value.reshape(-1), value.new_tensor([count, calls])))
            pieces.append(next(iter(self.moments.values())).new_tensor([int(okay)]))
            packed = torch.cat(pieces)
            world = _world()
            if world != self.data_parallel_size:
                raise RuntimeError("data-parallel world size differs")
            if world > 1:
                torch.distributed.all_reduce(packed)
            valid = torch.isfinite(packed).all() & (packed[-1] == world)
            offset = 0
            for name in names:
                size = self.moments[name].numel()
                valid &= packed[offset + size] == sample_count * self.expected_calls * world
                valid &= packed[offset + size + 1] == self.expected_calls * world
                offset += size + 2
            if not bool(valid):
                raise RuntimeError("moment coverage or finiteness differs")
            offset = 0
            for name in names:
                value = self.moments[name]
                size = value.numel()
                mean = packed[offset:offset + size].reshape_as(value) / packed[offset + size]
                if self.moments_initialized:
                    value.lerp_(mean, 1 - BETA)
                else:
                    value.copy_(mean)
                offset += size + 2
            self.moments_initialized = True
        elif not fit_okay:
            raise RuntimeError("weight fitting coverage is incomplete")
        self.step, self.update_active = step, False
        self.completed_updates += 1
        self.last_counts = {"accepted_step": step, "fitted_matrices": len(self.fit_calls),
            "weight_fit_calls": sum(self.fit_calls.values()),
            "unique_weight_encodes": len(self.fitted_cache),
            "moment_calls_per_matrix": self.expected_calls if self.moments else 0,
            "moment_sample_rows_per_call": min(SAMPLE_ROWS, self.tokens) if self.moments else 0,
            "moment_allreduces": int(bool(self.moments) and self.data_parallel_size > 1),
            **({"forward_calls": dict(sorted(self.forward_calls.items()))}
               if "forward" in self.selection or "weight_cache" in self.selection else {})}
        self.statistics.clear()
        self.fitted_cache.clear()
        self.forward_cache.clear()
        self.weight_storages.clear()
        return self.evidence()

    def reset_counts(self):
        super().reset_counts()
        if self.backward_morse_runtime is not None:
            self.backward_morse_runtime.reset_counts()

    def evidence(self):
        result = {**super().evidence(), "ablation": {**self.selection, **self.last_counts}}
        if self.backward_morse_runtime is not None:
            result["backward_morse"] = self.backward_morse_runtime.evidence()
        return result

    def snapshot(self):
        self._idle()
        if not self.bound or self.update_active or self.statistics:
            raise RuntimeError("ablation snapshot requires an accepted boundary")
        return {"config": deepcopy(self.config), "accepted_step": self.step,
                "start_step": self.start_step, "completed_updates": self.completed_updates,
                "moments_initialized": self.moments_initialized,
                "moments": canonical(self.moments)}

    def state_dict(self):
        self.snapshot()
        return {"config": deepcopy(self.config), "accepted_step": self.step,
                "start_step": self.start_step, "completed_updates": self.completed_updates,
                "moments_initialized": self.moments_initialized,
                "moments": {name: value.detach().clone() for name, value in self.moments.items()}}

    @torch.no_grad()
    def load_state_dict(self, saved, expected_step):
        self.snapshot()
        if (not isinstance(saved, dict) or set(saved) != {"config", "accepted_step", "moments",
                "start_step", "completed_updates", "moments_initialized"}
                or saved["config"] != self.config or type(expected_step) is not int or expected_step < 0
                or type(saved["accepted_step"]) is not int or saved["accepted_step"] != expected_step
                or type(saved["start_step"]) is not int or not 0 <= saved["start_step"] <= expected_step
                or type(saved["completed_updates"]) is not int
                or saved["completed_updates"] != expected_step - saved["start_step"]
                or type(saved["moments_initialized"]) is not bool
                or saved["moments_initialized"] != bool(self.moments and saved["completed_updates"])
                or not isinstance(saved["moments"], dict) or set(saved["moments"]) != set(self.moments)):
            raise ValueError("ablation checkpoint configuration or step differs")
        for name, target in self.moments.items():
            value = saved["moments"][name]
            if (not torch.is_tensor(value) or value.dtype != torch.float32 or value.shape != target.shape
                    or not bool(torch.isfinite(value).all()) or not bool((value >= 0).all())):
                raise ValueError("ablation checkpoint moment tensor differs")
        for name, target in self.moments.items():
            target.copy_(saved["moments"][name])
        self.step = expected_step
        self.start_step, self.completed_updates = saved["start_step"], saved["completed_updates"]
        self.moments_initialized = saved["moments_initialized"]

    def save_checkpoint(self, step, *, directory=None, rank=None):
        directory = self.directory if directory is None else Path(directory)
        rank = self.rank if rank is None else rank
        if directory is None or step != self.step or rank != self.rank:
            raise ValueError("ablation checkpoint requires its accepted directory/step")
        path = _sidecar(directory, step, self.rank)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".pt.tmp-{os.getpid()}")
        torch.save(self.state_dict(), temporary)
        os.replace(temporary, path)
        receipt = {"schema": 1, "rank": self.rank, "step": step, "path": str(path),
            "bytes": path.stat().st_size, "sha256": _digest(path),
            "config_sha256": fingerprint(self.config), "snapshot": self.snapshot()}
        atomic_json(path.with_suffix(".json"), receipt)
        return receipt

    def restore_checkpoint(self, directory, step, expected_snapshot=None):
        receipt = validate_checkpoint(directory, step, self.rank, expected_snapshot)
        if receipt["config_sha256"] != fingerprint(self.config):
            raise ValueError("ablation checkpoint configuration differs")
        self.load_state_dict(torch.load(_sidecar(directory, step, self.rank),
                                        map_location="cpu", weights_only=True), step)
        if self.snapshot() != receipt["snapshot"]:
            raise ValueError("exact ablation restoration differs")

    def close(self):
        self.update_active = False
        self.statistics.clear()
        self.fitted_cache.clear()
        self.forward_cache.clear()
        self.weight_storages.clear()
        super().close()


class StockForwardAblationAdapter(MsEdenAdapter, Quartet2AblationAdapter):
    """Stock TE NVFP4 forward paired with a Morse backward (for NVIDIA-forward ablation)."""

    def __init__(self, **selection):
        Quartet2AblationAdapter.__init__(self, **selection)
        if self.forward != "stock":
            raise ValueError("the stock-forward adapter takes forward='stock'")
        stock = ms_eden_recipe_settings()
        self.settings.update({key: stock[key] for key in ("forward", "forward_weight_cache", "forward_weight_scaling",
                                                          "backward_source", "saved_forward_storage")},
                             backward_decode="native_te_dequantize_to_bfloat16_before_the_morse_backward")

    def bind(self, context, **options):
        return Quartet2AblationAdapter.bind(self, context, **options)

    def bind_modules(self, modules, expected_shapes, *, tokens):
        MsEdenAdapter.bind_modules(self, modules, expected_shapes, tokens=tokens)
        return self._configure(modules, tokens)

    def _encode_saved(self, decoded, rotation):
        return self.backend.quantize_saved(decoded, rotation)


@contextmanager
def quartet2_ablation_runtime(*, weight_fit="stock", backward="both_eden",
                              backend="optimized", fitter=None,
                              forward="four_six", weight_cache="per_forward"):
    validate_selection(weight_fit, backward, forward, weight_cache)
    with ExitStack() as scopes:
        morse_rt = None
        if backward in MORSE_BACKWARD:
            from .morse import morse_runtime
            morse_rt = scopes.enter_context(morse_runtime(rule=backward.removeprefix("morse_"), block=64))
        adapter = (StockForwardAblationAdapter if forward == "stock" else Quartet2AblationAdapter)(
            weight_fit=weight_fit, backward=backward, backend=backend, fitter=fitter,
            forward=forward, weight_cache=weight_cache)
        try:
            adapter.backward_morse_runtime = morse_rt
            if morse_rt is not None:
                adapter.settings["backward_morse"] = deepcopy(morse_rt.evidence())
            yield adapter
        finally:
            adapter.close()
