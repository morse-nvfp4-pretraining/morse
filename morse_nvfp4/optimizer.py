"""Native Megatron Muon (with batched Newton-Schulz) and AdamW configuration, parameter audits, and norm environment."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib import import_module
import math
import os
from typing import Any, Iterable

from .models import ModelSpec, bare_name, check_precision, validate_provider


SETTINGS = {
    "optimizer": "muon", "lr": 3e-4, "min_lr": 3e-5,
    "decoupled_lr": None, "decoupled_min_lr": None,
    "weight_decay": .1, "decoupled_weight_decay": True, "clip_grad": 1.,
    "muon_momentum": .95, "muon_nesterov": True, "muon_num_ns_steps": 5,
    "muon_coefficient_type": "simple", "muon_scale_mode": "spectral",
    "muon_extra_scale_factor": .2, "muon_fp32_matmul_prec": "medium",
    "muon_split_qkv": True, "muon_tp_mode": "blockwise", "muon_scalar_optimizer": "adam",
    "adam_beta1": .9, "adam_beta2": .95, "adam_eps": 1e-8,
    "bf16": True, "fp16": False, "use_distributed_optimizer": False,
    "use_layer_wise_distributed_optimizer": True, "use_precision_aware_optimizer": False,
    "optimizer_cuda_graph": False, "overlap_param_gather": False,
    "overlap_param_gather_with_optimizer_step": False,
}
DDP_SETTINGS = {
    "bucket_size": 40000000, "num_buckets": None, "use_distributed_optimizer": False,
    "overlap_grad_reduce": True, "overlap_param_gather": False, "grad_reduce_in_fp32": True,
    "fp8_param_gather": False, "fp4_param_gather": False,
}
DTYPE_FIELDS = {"params_dtype": "bfloat16", "main_params_dtype": "float32",
                "main_grads_dtype": "float32", "exp_avg_dtype": "float32",
                "exp_avg_sq_dtype": "float32"}
ADAMW_SETTINGS = {"optimizer": "adam", "use_layer_wise_distributed_optimizer": False}

NORMALIZATION_ENVIRONMENT = {
    "stock": {},
    "cudnn": {
        "NVTE_NORM_FWD_USE_CUDNN": "1",
        "NVTE_NORM_BWD_USE_CUDNN": "1",
        "NVTE_FWD_LAYERNORM_SM_MARGIN": "0",
        "NVTE_BWD_LAYERNORM_SM_MARGIN": "0",
    },
}


def apply_normalization_kernels(config: dict, environ=None) -> dict:
    """Apply TE cuDNN normalization environment variables when selected (used by Gemma-3-1B)."""
    environ = os.environ if environ is None else environ
    mode = config.get("normalization_kernels", "stock")
    if mode not in NORMALIZATION_ENVIRONMENT:
        raise ValueError(f"normalization_kernels must be one of {sorted(NORMALIZATION_ENVIRONMENT)}")
    selected = NORMALIZATION_ENVIRONMENT[mode]
    environ.update(selected)
    return dict(selected)


def optimizer_selection(value: str = "muon") -> str:
    if value not in ("muon", "adamw"):
        raise ValueError("optimizer must be muon or adamw")
    return value


def settings_for(spec: ModelSpec, optimizer: str = "muon") -> dict:
    if optimizer_selection(optimizer) == "adamw":
        return {**SETTINGS, **ADAMW_SETTINGS}
    return dict(SETTINGS)


def audit_parameter_routing(named_parameters: Iterable, spec: ModelSpec, *, optimizer: str = "muon") -> dict:
    """Verify parameter routing (Muon on hidden 2D matrices, auxiliary AdamW on embeddings/1D norms; or AdamW on all)."""
    adamw = optimizer_selection(optimizer) == "adamw"
    expected, identities, names_seen = spec.parameter_shapes(), {}, set()
    for raw_name, parameter in named_parameters:
        name = bare_name(raw_name)
        if name in names_seen:
            raise ValueError(f"duplicate parameter name: {name}")
        names_seen.add(name)
        if not parameter.requires_grad:
            raise ValueError(f"unexpected frozen parameter: {name}")
        entry = identities.setdefault(id(parameter), {"parameter": parameter, "names": []})
        entry["names"].append(name)
    rows = []
    embedding = "embedding.word_embeddings.weight"
    for entry in identities.values():
        names = sorted(entry["names"])
        if len(names) > 1 and set(names) != {embedding, "output_layer.weight"}:
            raise ValueError(f"unexpected tied aliases: {names}")
        name = embedding if embedding in names else names[0]
        parameter = entry["parameter"]
        shape = tuple(parameter.shape)
        if name not in expected or shape != expected[name]:
            raise ValueError(f"unexpected parameter or shape: {name} {shape}")
        tagged = bool(getattr(parameter, "is_embedding_or_output_parameter", False))
        if tagged != (name == embedding or (not spec.tie_embeddings and name == "output_layer.weight")):
            raise ValueError(f"incorrect embedding/output optimizer tag: {name}")
        family = "adam" if adamw or tagged or len(shape) != 2 else "muon"
        logical = []
        if family == "muon":
            logical = ([list(shape)] if not name.endswith("self_attention.linear_qkv.weight") else
                       [[section * spec.num_query_groups, spec.hidden_size]
                        for section in spec.qkv_split_shapes])
        rows.append({"name": name, "aliases": names, "shape": list(shape),
                     "numel": math.prod(shape), "optimizer": family,
                     "weight_decay": .1, "orthogonalization_shapes": logical})
    if {row["name"] for row in rows} != set(expected):
        raise ValueError("native parameter inventory is incomplete")
    counts = {"total_tensors": len(rows), "total_parameters": sum(row["numel"] for row in rows)}
    for family in ("muon", "adam"):
        subset = [row for row in rows if row["optimizer"] == family]
        counts[f"{family}_tensors"] = len(subset)
        counts[f"{family}_parameters"] = sum(row["numel"] for row in subset)
    return {"model": spec.name, "parameters": sorted(rows, key=lambda row: row["name"]),
            "counts": counts, **({"optimizer": "adamw"} if adamw else {}), "fc1_policy": "fused_gate_up",
            "qkv_policy": "split_q_gate_k_v" if spec.hybrid else "split_q_k_v",
            "gdn_policy": "fused_q_k_v_z_beta_alpha" if spec.hybrid else None}


@dataclass
class NativeMuonOverrides:
    """Megatron-Bridge override provider: retain 0.1 decoupled weight decay across every parameter family."""
    spec: ModelSpec
    precision: str
    optimizer: str = "muon"
    bf16_last_layers: int = 0
    min_lr: float | None = None
    lr: float | None = None

    def build_config_overrides(self, context: Any) -> dict:
        chunks = context.model if isinstance(context.model, list) else [context.model]
        if len(chunks) != 1:
            raise ValueError("training requires one unsharded model chunk")
        validate_provider(chunks[0].config, self.spec, self.precision)
        audit_parameter_routing(chunks[0].named_parameters(remove_duplicate=False), self.spec,
                                optimizer=self.optimizer)
        return {}


def _set(obj: Any, values: dict, label: str) -> None:
    for name, value in values.items():
        if not hasattr(obj, name):
            raise RuntimeError(f"Megatron stack lacks {label}.{name}")
        setattr(obj, name, value)


def configure(cfg: Any, spec: ModelSpec, precision: str, *, optimizer: str = "muon",
              bf16_last_layers: int = 0, min_lr: float | None = None, lr: float | None = None):
    """Apply native Muon or AdamW settings and precision presets to a Megatron-Bridge ConfigContainer."""
    import torch
    from megatron.core.optimizer.emerging_optimizers import validate_coefficient_type
    check_precision(precision)
    optimizer_selection(optimizer)
    validate_provider(cfg.model, spec, precision)
    validate_coefficient_type("simple")
    _set(cfg.optimizer, {**settings_for(spec, optimizer), **({"min_lr": min_lr} if min_lr is not None else {}),
                        **({"lr": lr} if lr is not None else {}),
                        **{name: getattr(torch, value) for name, value in DTYPE_FIELDS.items()}}, "optimizer")
    _set(cfg.ddp, DDP_SETTINGS, "ddp")
    _set(cfg.scheduler, {"start_weight_decay": .1, "end_weight_decay": .1,
                         "weight_decay_incr_style": "constant"}, "scheduler")
    _set(cfg.model, {"bf16": True, "fp16": False, "params_dtype": torch.bfloat16,
                     "pipeline_dtype": torch.bfloat16, "qk_clip": False,
                     "log_max_attention_logit": False, "fp8": None, "fp8_param": False,
                     "fp4_param": False, "tp_comm_overlap": False,
                     "cuda_graph_impl": "none", "cross_entropy_loss_fusion": True,
                     "cross_entropy_fusion_impl": "te"}, "model")
    cfg.mixed_precision = "bf16_mixed"
    if precision == "nvfp4":
        from megatron.bridge.training.mixed_precision import get_mixed_precision_config
        mixed = get_mixed_precision_config("bf16_with_nvfp4_mixed")
        mixed.fp4_param_gather = False
        mixed.first_last_layers_bf16 = bf16_last_layers > 0
        mixed.num_layers_at_start_in_bf16 = 0
        mixed.num_layers_at_end_in_bf16 = bf16_last_layers
        cfg.mixed_precision = mixed
    elif precision == "mxfp8":
        from megatron.bridge.training.mixed_precision import get_mixed_precision_config
        mixed = get_mixed_precision_config("bf16_with_mxfp8_mixed")
        mixed.fp8_param_gather = False
        mixed.reuse_grad_buf_for_mxfp8_param_ag = False
        cfg.mixed_precision = mixed
    cfg.comm_overlap = None
    cfg.optimizer_config_override_provider = NativeMuonOverrides(
        spec, precision, optimizer, bf16_last_layers, min_lr, lr)
    return cfg


def validate_config(cfg: Any, spec: ModelSpec, precision: str, *, optimizer: str | None = None) -> None:
    """Recheck resolved settings after Megatron-Bridge applies precision presets."""
    import torch
    actual = optimizer_selection(getattr(cfg.optimizer_config_override_provider, "optimizer", "muon"))
    if optimizer is not None and actual != optimizer_selection(optimizer):
        raise RuntimeError("resolved optimizer selector differs from the requested contract")
    validate_provider(cfg.model, spec, precision)
    overrides = cfg.optimizer_config_override_provider
    min_lr, layers = getattr(overrides, "min_lr", None), getattr(overrides, "bf16_last_layers", 0)
    if (bool(getattr(cfg.model, "first_last_layers_bf16", False)) != (layers > 0)
            or getattr(cfg.model, "num_layers_at_start_in_bf16", 0) != 0
            or (layers and getattr(cfg.model, "num_layers_at_end_in_bf16", None) != layers)):
        raise RuntimeError("resolved BF16 final layers differ from the requested contract")
    lr = getattr(overrides, "lr", None)
    settings = {**settings_for(spec, actual), **({"min_lr": min_lr} if min_lr is not None else {}),
                **({"lr": lr} if lr is not None else {})}
    for label, obj, expected in (("optimizer", cfg.optimizer, settings),
                                 ("ddp", cfg.ddp, DDP_SETTINGS)):
        for key, value in expected.items():
            if getattr(obj, key, object()) != value:
                raise RuntimeError(f"resolved {label}.{key} differs from the native {actual} contract")
    for key, value in DTYPE_FIELDS.items():
        if getattr(cfg.optimizer, key, None) != getattr(torch, value):
            raise RuntimeError(f"resolved optimizer dtype differs: {key}")
    if cfg.model.params_dtype != torch.bfloat16:
        raise RuntimeError("model parameters must remain BF16")


def merge_owners(records: list[dict], expected: set[str], *, layerwise: bool,
                 replicas: int | None = None) -> tuple[dict, dict]:
    world = len(records)
    if not world or [record["rank"] for record in records] != list(range(world)):
        raise RuntimeError("missing or unordered optimizer owner ranks")
    owners, masters = {}, {}
    for record in records:
        for name, fingerprint in record["masters"].items():
            if name not in expected:
                raise RuntimeError(f"unexpected optimizer owner: {name}")
            owners.setdefault(name, []).append(record["rank"])
            if name in masters and masters[name] != fingerprint:
                raise RuntimeError(f"replicated FP32 masters disagree: {name}")
            masters[name] = fingerprint
    multiplicity = 1 if layerwise else (replicas or world)
    if set(owners) != expected or any(len(ranks) != multiplicity for ranks in owners.values()):
        raise RuntimeError("FP32 master ownership does not match the configured native optimizer")
    return {"passed": True, "expected_owner_multiplicity": multiplicity,
            "unique_parameters": len(owners), "owners": owners}, masters


def actual_optimizer_audit(context: Any, spec: ModelSpec, *, require_state: bool = False,
                           require_gradients: bool | None = None) -> tuple[dict, dict]:
    """Verify actual optimizer wrapper, FP32 master identity, and state finiteness."""
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from .evidence import HASH_THREADS, canonical, settled
    if require_gradients is None:
        require_gradients = require_state
    cfg = context.state.cfg
    precision = cfg.optimizer_config_override_provider.precision
    selected = optimizer_selection(getattr(cfg.optimizer_config_override_provider, "optimizer", "muon"))
    validate_config(cfg, spec, precision)
    chunks = context.model if isinstance(context.model, list) else [context.model]
    if len(chunks) != 1:
        raise RuntimeError("optimizer audit requires one model chunk")
    inventory = audit_parameter_routing(chunks[0].named_parameters(remove_duplicate=False), spec, optimizer=selected)
    expected = {row["name"]: row["optimizer"] for row in inventory["parameters"]}
    identities, local_masters = {}, {}
    layerwise = cfg.optimizer.use_layer_wise_distributed_optimizer
    hashes = ThreadPoolExecutor(HASH_THREADS)
    for raw_name, parameter in chunks[0].named_parameters():
        name = bare_name(raw_name)
        if parameter.dtype != torch.bfloat16 or not torch.isfinite(parameter).all().item():
            raise RuntimeError(f"model parameter must be finite BF16: {name}")
        if require_gradients:
            grad = getattr(parameter, "main_grad", None)
            if grad is None or grad.dtype != torch.float32 or not torch.isfinite(grad).all().item():
                raise RuntimeError(f"missing finite full FP32 gradient: {name}")
        master = getattr(parameter, "main_param", None)
        if master is None:
            if not layerwise:
                raise RuntimeError(f"missing FP32 master: {name}")
            continue
        if (master.dtype != torch.float32 or tuple(master.shape) != tuple(parameter.shape)
                or not torch.isfinite(master).all().item()):
            raise RuntimeError(f"invalid FP32 master: {name}")
        if not require_state and not torch.equal(master, parameter.float()):
            raise RuntimeError(f"initial FP32 master differs from BF16 parameter: {name}")
        if id(master) in identities:
            raise RuntimeError("distinct model weights share one optimizer master")
        identities[id(master)] = name
        local_masters[name] = canonical(master, hashes.submit)
    hashes.shutdown()
    local_masters = settled(local_masters)
    groups, parameters, observed = [], [], set()
    wrappers = getattr(context.optimizer, "chained_optimizers", [context.optimizer])
    for wrapper in wrappers:
        native = wrapper.optimizer
        class_name = f"{type(native).__module__}.{type(native).__name__}"
        if "Muon" not in type(native).__name__ and "Adam" not in type(native).__name__:
            raise RuntimeError(f"unexpected native optimizer: {class_name}")
        family = "muon" if "Muon" in type(native).__name__ else "adam"
        if selected == "adamw" and (family != "adam" or not getattr(native, "adam_w_mode", False)):
            raise RuntimeError("AdamW requires decoupled-decay FusedAdam on every parameter")
        if family == "muon":
            if not native.split_qkv or list(native.qkv_split_shapes) != list(spec.qkv_split_shapes):
                raise RuntimeError("stock Muon QKV/gate split does not match the model")
            if native.fp32_matmul_prec != settings_for(spec)["muon_fp32_matmul_prec"]:
                raise RuntimeError("Muon's Newton-Schulz matmul precision differs from the model's setting")
        for group in native.param_groups:
            names = []
            for master in group["params"]:
                name = identities.get(id(master))
                if name is None or name in observed or expected[name] != family:
                    raise RuntimeError("native optimizer routing/master identity mismatch")
                if group.get("weight_decay") != .1:
                    raise RuntimeError(f"native optimizer weight decay differs from 0.1: {name}")
                observed.add(name)
                names.append(name)
                state = native.state.get(master, {})
                if require_state and not state:
                    raise RuntimeError(f"missing native optimizer state: {name}")
                tensors = {}
                for key, value in state.items():
                    if torch.is_tensor(value) and value.is_floating_point():
                        if value.dtype != torch.float32 or not torch.isfinite(value).all().item():
                            raise RuntimeError(f"optimizer state must be finite FP32: {name}/{key}")
                        tensors[key] = {"dtype": str(value.dtype), "shape": list(value.shape)}
                parameters.append({"name": name, "family": family, "class": class_name,
                    "master_dtype": str(master.dtype), "main_param_identity_verified": True,
                    "state_present": bool(state), "state_tensors": tensors})
            groups.append({"class": class_name, "family": family, "names": sorted(names),
                           "lr": float(group["lr"]), "weight_decay": group["weight_decay"],
                           **({"fp32_matmul_prec": native.fp32_matmul_prec} if family == "muon" else {})})
    if observed != set(local_masters):
        raise RuntimeError("optimizer groups do not cover exactly the locally owned masters")
    if torch.distributed.is_initialized():
        records = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(records, {"rank": torch.distributed.get_rank(), "masters": local_masters})
    else:
        records = [{"rank": 0, "masters": local_masters}]
    ownership, masters = merge_owners(records, set(expected), layerwise=layerwise,
                                      replicas=getattr(cfg, "data_parallel_size", None))
    return {"passed": True, "inventory": inventory, "actual_groups": groups,
            "parameters": parameters, "global_ownership": ownership,
            "optimizer": selected, "stock_muon_update": selected == "muon",
            "state_checked": require_state,
            "finite_fp32_gradients_checked": require_gradients,
            "master_dtype": "torch.float32"}, masters


def batched_muon_class(native_cls, muon_utils, utils):
    """Native Muon subclass whose Newton-Schulz runs batched over same-shape matrices."""
    import torch

    class BatchedMuon(native_cls):
        chunk_bytes = 1 << 30

        def _batchable(self, p):
            if self.split_qkv and self.is_qkv_fn(p):
                return False
            if self.tp_mode != "blockwise" and getattr(p, "partition_dim", None) not in (None, -1):
                return False
            group = None
            if self.pg_collection:
                group = self.pg_collection.gtp_remat
            return group is None or group.size() <= 1

        @torch.no_grad()
        def step(self, closure=None):
            if getattr(self, "weight_decay_method", "l2") != "decoupled":
                raise RuntimeError("batched Muon requires decoupled weight decay")
            loss = None if closure is None else closure()
            for group in self.param_groups:
                self._init_group(group)
                lr, decay, momentum = group["lr"], group["weight_decay"], group["momentum"]
                options = {k: v for k, v in group.items() if k != "params"}
                shapes, single = {}, []
                for p in group["params"]:
                    if p.grad is not None:
                        (shapes.setdefault((tuple(p.shape), p.dtype), []) if self._batchable(p) else single).append(p)
                single += [ps[0] for ps in shapes.values() if len(ps) == 1]
                for p in single:
                    state = self.state[p]
                    self._apply_weight_decay_inplace(p, p.grad, lr, decay)
                    state["momentum_buffer"].lerp_(p.grad, 1 - momentum)
                    grad = p.grad.lerp(state["momentum_buffer"], momentum) if self.nesterov else state["momentum_buffer"]
                    with utils.fp32_matmul_precision(self.fp32_matmul_prec):
                        update = self.orthogonalize(p, grad, **options)
                    p.add_(update, alpha=-lr)
                for same in (ps for ps in shapes.values() if len(ps) > 1):
                    size = max(1, self.chunk_bytes // (same[0].numel() * same[0].element_size()))
                    for params in (same[start:start + size] for start in range(0, len(same), size)):
                        grads = [p.grad for p in params]
                        buffers = [self.state[p]["momentum_buffer"] for p in params]
                        if decay != 0.0:
                            torch._foreach_add_(params, params, alpha=-decay * lr)
                        torch._foreach_lerp_(buffers, grads, 1 - momentum)
                        ahead = torch._foreach_lerp(grads, buffers, momentum) if self.nesterov else buffers
                        with utils.fp32_matmul_precision(self.fp32_matmul_prec):
                            updates = self.scaled_orthogonalize_fn(torch.stack(ahead), None, None)
                        torch._foreach_add_(params, list(updates.unbind(0)), alpha=-lr)
            return loss

    stock_step = muon_utils.newton_schulz_step

    def newton_schulz_step(X, a, b, c, tp_group=None):
        if X.ndim == 2:
            return stock_step(X, a, b, c, tp_group=tp_group)
        if tp_group is not None:
            raise RuntimeError("batched Newton-Schulz takes unsharded matrices")
        A = X @ X.mT
        B = torch.baddbmm(A, A, A, alpha=c, beta=b)
        return torch.baddbmm(X, B, X, alpha=1.0, beta=a)

    BatchedMuon.__name__ = BatchedMuon.__qualname__ = "Batched" + native_cls.__name__
    return BatchedMuon, newton_schulz_step


@contextmanager
def batched_muon_runtime(*, _emerging=None, _muon_utils=None, _utils=None):
    """Construct native Muon as its batched subclass with batch-aware Newton-Schulz."""
    if _emerging is None:
        try:
            import_module("megatron.core")
        except ModuleNotFoundError:
            yield
            return
    emerging = _emerging or import_module("megatron.core.optimizer.emerging_optimizers")
    muon_utils = _muon_utils or import_module("emerging_optimizers.orthogonalized_optimizers.muon_utils")
    utils = _utils or import_module("emerging_optimizers.utils")
    entry = emerging._EMERGING_OPTIMIZERS["muon"]
    if entry.optimizer_cls is not emerging.TensorParallelMuon:
        raise RuntimeError("batched Muon requires the unchanged native Muon registry")
    native = entry.optimizer_cls
    if native.pre_weight_update_fn_inplace is not native.__mro__[1].pre_weight_update_fn_inplace:
        raise RuntimeError("batched Muon assumes the stock weight-update hooks")
    batched, step = batched_muon_class(native, muon_utils, utils)
    stock_step = muon_utils.newton_schulz_step
    emerging._EMERGING_OPTIMIZERS["muon"] = replace(entry, optimizer_cls=batched)
    muon_utils.newton_schulz_step = step
    try:
        yield
    finally:
        emerging._EMERGING_OPTIMIZERS["muon"] = entry
        muon_utils.newton_schulz_step = stock_step


@contextmanager
def optimizer_runtime(selected="muon", *, _emerging=None):
    selected = optimizer_selection(selected)
    if selected == "muon":
        with batched_muon_runtime(_emerging=_emerging):
            yield
        return
    yield
