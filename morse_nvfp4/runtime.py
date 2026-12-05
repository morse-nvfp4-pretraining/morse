"""Megatron-Bridge training, throughput benchmark, checkpoint resume, and branching runtime."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from decimal import Decimal, ROUND_CEILING
import faulthandler
from functools import wraps
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

from .ablation_protocol import contract as quartet_ablation_contract
from .evidence import (
    atomic_json,
    bare_name,
    data_parallel_rank,
    data_parallel_size,
    fingerprint,
    gather,
    preserve_rng,
    state_snapshot,
    timing_summary,
    world_size,
)

SCHEDULE_FIELDS = ("lr_schedule", "lr_wsd_decay_fraction", "lr_wsd_decay_style", "min_lr_ratio", "peak_lr")
FAILURE_EXIT_SECONDS = 180
READ_AHEAD_UPDATES = 12


def throughput_selection(config):
    from .models import QWEN35_MODELS
    defaults = (("ce_overwrite", "mix", "time_major") if config.get("model") in QWEN35_MODELS
                else ("stock", "stock", "stock"))
    return {**{key: config.get(key, default) for key, default in zip(
        ("throughput_loss", "throughput_conv", "throughput_gdn_split"), defaults)},
        "throughput_gdn_split_block_size": config.get("throughput_gdn_split_block_size", 2048)}


def throughput_contract(config):
    contract = throughput_selection(config)
    if all(contract[key] == "stock" for key in
           ("throughput_loss", "throughput_conv", "throughput_gdn_split")):
        return None
    if contract["throughput_gdn_split"] == "stock":
        del contract["throughput_gdn_split_block_size"]
    return contract


def validate_throughput_checkpoint(directory, step, rank, config):
    path = Path(directory) / f"throughput-checkpoint-{step:04d}.json"
    contract = throughput_contract(config)
    if not path.exists() and contract is None:
        return
    if not path.is_file():
        raise ValueError("checkpoint throughput selector receipt is missing")
    receipt = json.loads(path.read_text())
    expected = {"schema_version": 1, "step": step, "rank": rank, "contract": contract}
    if receipt != expected:
        raise ValueError("checkpoint throughput selector contract differs")


def training_budget(config):
    """Round the requested tokens-per-parameter budget up to complete global updates."""
    from .models import get_spec
    ratio = config.get("tokens_per_parameter")
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("tokens_per_parameter must be finite and positive")
    parameters = get_spec(config["model"]).parameters
    requested = Decimal(str(ratio)) * parameters
    tokens_per_update = config["global_batch_size"] * config["sequence_length"]
    updates = int((requested / tokens_per_update).to_integral_value(rounding=ROUND_CEILING))
    stop = config.get("max_updates", updates)
    if type(stop) is not int or not 1 <= stop <= updates:
        raise ValueError("max_updates must be within the requested training budget")
    return {"parameters": parameters, "tokens_per_parameter": ratio,
            "requested_loss_tokens": int(requested.to_integral_value(rounding=ROUND_CEILING)),
            "tokens_per_update": tokens_per_update, "train_updates": updates,
            "rounded_loss_tokens": updates * tokens_per_update,
            "stop_updates": stop, "stop_loss_tokens": stop * tokens_per_update,
            "rounding": "up to a complete global batch"}


def wsd_decay_updates(config, horizon):
    return max(1, round(config["lr_wsd_decay_fraction"] * horizon))


def decay_branch(config, directory=None):
    """WSD run branched from a stable-phase checkpoint of a longer WSD run."""
    value = config.get("decay_branch")
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {"stage", "step"}
            or not isinstance(value["stage"], str) or not Path(value["stage"]).is_absolute()
            or type(value["step"]) is not int or value["step"] <= 0):
        raise ValueError("decay_branch requires {'stage': absolute_path, 'step': positive_int}")
    if directory is not None and Path(directory).resolve() != Path(value["stage"]).resolve():
        return None
    return value


def warmup_branch(config, directory=None):
    """NVFP4 run branched from a BF16 or MXFP8 warm-up checkpoint (starts a fresh ablation adapter)."""
    value = config.get("warmup_branch")
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {"stage", "step"}
            or not isinstance(value["stage"], str) or not Path(value["stage"]).is_absolute()
            or type(value["step"]) is not int or value["step"] <= 0):
        raise ValueError("warmup_branch requires {'stage': absolute_path, 'step': positive_int}")
    if directory is not None and Path(directory).resolve() != Path(value["stage"]).resolve():
        return None
    return value


def saved_checkpoint_step(directory, config=None):
    """Return the latest complete checkpoint step whose per-rank receipts exist and match."""
    directory = Path(directory)
    checkpoints = directory / "checkpoints"
    value = (checkpoints / "latest_checkpointed_iteration.txt").read_text().strip()
    if not value.isdigit() or int(value) <= 0:
        raise ValueError("no completed numbered checkpoint is available")
    if config is None:
        runtime = directory / "rank-0000/runtime.json"
        config = json.loads(runtime.read_text())["config"] if runtime.exists() else {}
    candidates = sorted({int(path.name[5:]) for path in checkpoints.iterdir()
        if path.is_dir() and path.name.startswith("iter_") and path.name[5:].isdigit()
        and 0 < int(path.name[5:]) <= int(value)
        and path.name == f"iter_{int(path.name[5:]):07d}"}, reverse=True)
    w_branch = warmup_branch(config, directory)
    if w_branch is not None:
        candidates = [step for step in candidates if step == w_branch["step"]]
    d_branch = decay_branch(config, directory)
    if d_branch is not None:
        candidates = [step for step in candidates if step == d_branch["step"]]
    ranks = world_size(config)
    for step in candidates:
        paths = [directory / f"rank-{rank:04d}/checkpoint-{step:04d}.json" for rank in range(ranks)]
        cursors = [directory / f"rank-{rank:04d}/data-cursor-{step:04d}.json" for rank in range(ranks)]
        throughput_paths = ([directory / f"rank-{rank:04d}/throughput-checkpoint-{step:04d}.json"
                             for rank in range(ranks)] if throughput_contract(config) is not None else [])
        if not all(path.is_file() for path in paths + throughput_paths + (cursors if "dataset_manifest" in config else [])):
            continue
        samples = None
        for rank, path in enumerate(paths):
            validate_throughput_checkpoint(path.parent, step, rank, config)
            receipt = json.loads(path.read_text())
            if not isinstance(receipt, dict):
                raise ValueError("checkpoint state receipt is malformed")
            consumed = receipt.get("consumed_train_samples")
            if (type(receipt.get("step")) is not int or receipt["step"] != step
                    or type(consumed) is not int or consumed <= 0
                    or consumed % step or (samples is not None and consumed != samples)
                    or ("global_batch_size" in config and consumed != step * config["global_batch_size"])):
                raise ValueError("checkpoint state step/sample receipts differ")
            samples = consumed
            if quartet_ablation_contract(config) is not None and w_branch is None:
                from .ablation_protocol import validate_checkpoint
                validate_checkpoint(path.parent, step, rank, receipt.get("quartet2_ablation"))
            if "dataset_manifest" in config:
                cursor = json.loads(cursors[rank].read_text())
                if not isinstance(cursor, dict):
                    raise ValueError("checkpoint real-data cursor is malformed")
                expected = {"global_batch_size": config["global_batch_size"],
                            "micro_batch_size": config["micro_batch_size"],
                            "data_parallel_size": ranks, "data_parallel_rank": data_parallel_rank(rank, config),
                            "consumed_microbatches": consumed // (ranks * config["micro_batch_size"])}
                if any(type(cursor.get(key)) is not int or cursor[key] != expected_value
                       for key, expected_value in expected.items()):
                    raise ValueError("checkpoint real-data cursor differs from state samples")
        return step
    raise FileNotFoundError("no complete acknowledged checkpoint with all required rank receipts")


def validate_config(config):
    from .models import QWEN35_MODELS, TRAINING_MODELS, check_bf16_last_layers, get_spec
    from .optimizer import NORMALIZATION_ENVIRONMENT, optimizer_selection

    if config.get("model") not in TRAINING_MODELS:
        raise ValueError(f"unsupported model: {config.get('model')!r}; choose {', '.join(TRAINING_MODELS)}")
    spec = get_spec(config["model"])
    if config.get("normalization_kernels", "stock") not in NORMALIZATION_ENVIRONMENT:
        raise ValueError(f"normalization_kernels must be one of {sorted(NORMALIZATION_ENVIRONMENT)}")
    optimizer_selection(config.get("optimizer", "muon"))
    quartet_ablation_contract(config)
    if config.get("precision") not in ("bf16", "nvfp4", "mxfp8"):
        raise ValueError("precision must be bf16, nvfp4 or mxfp8")
    if config["precision"] == "mxfp8" and config.get("nvfp4_bf16_last_layers", 0):
        raise ValueError("nvfp4_bf16_last_layers applies to NVFP4 only")
    linear = config.get("linear_quantization", "stock")
    if linear not in ("stock", "quartet2"):
        raise ValueError("linear_quantization must be stock or quartet2")
    if linear == "quartet2":
        if config["precision"] != "nvfp4":
            raise ValueError("linear_quantization='quartet2' requires precision='nvfp4'")
        if config.get("quartet2_backend", "optimized") not in ("reference", "optimized"):
            raise ValueError("quartet2_backend must be reference or optimized")
    elif "quartet2_backend" in config:
        raise ValueError("quartet2_backend requires linear_quantization='quartet2'")
    selectors = {"throughput_loss": ("stock", "ce_overwrite"),
                 "throughput_conv": ("stock", "mix"),
                 "throughput_gdn_split": ("stock", "time_major")}
    supported_fields = {*selectors, "throughput_gdn_split_block_size"}
    if any(key.startswith("throughput_") and key not in supported_fields for key in config):
        raise ValueError("unsupported throughput selector")
    selected_throughput = throughput_selection(config)
    for key, values in selectors.items():
        if selected_throughput[key] not in values:
            raise ValueError(f"{key} must be {' or '.join(values)}")
    if "throughput_gdn_split_block_size" in config:
        if type(config["throughput_gdn_split_block_size"]) is not int or config["throughput_gdn_split_block_size"] != 2048:
            raise ValueError("throughput_gdn_split_block_size must be 2048")
    if throughput_contract(config) is not None:
        conv, split = (selected_throughput[key] != "stock" for key in ("throughput_conv", "throughput_gdn_split"))
        if (conv or split) and config["model"] not in QWEN35_MODELS:
            raise ValueError("GDN throughput optimizations apply to Qwen3.5 only")
        if (conv or split) and (config["sequence_length"] != 8192 or config["micro_batch_size"] not in (4, 8)):
            raise ValueError("GDN throughput optimizations require sequence_length=8192 and micro_batch_size in (4, 8)")
    for key in ("sequence_length", "micro_batch_size", "global_batch_size", "warmup_updates",
                "measured_updates", "seed"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    ranks = data_parallel_size(config)
    if type(ranks) is not int or ranks < 1:
        raise ValueError("data_parallel_size must be a positive integer")
    if config["global_batch_size"] % (ranks * config["micro_batch_size"]):
        raise ValueError("global_batch_size must be divisible by data_parallel_size * micro_batch_size")
    if "dataset_manifest" in config:
        if not isinstance(config.get("dataset_manifest"), str) or not config["dataset_manifest"]:
            raise ValueError("dataset_manifest must be a non-empty path string")
        sha = config.get("dataset_manifest_sha256")
        if sha is not None and (not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)):
            raise ValueError("dataset_manifest_sha256 must be a 64-character lowercase hex string")
    if "tokens_per_parameter" in config:
        for key in ("checkpoint_interval", "validation_interval", "validation_sequences", "lr_warmup_updates"):
            if type(config.get(key)) is not int or config[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if config["validation_sequences"] % ranks:
            raise ValueError("validation_sequences must be divisible by data_parallel_size")
        training_budget(config)
    layers = config.get("nvfp4_bf16_last_layers", 0)
    check_bf16_last_layers(spec, config["precision"], layers)
    if layers and linear == "quartet2" and quartet_ablation_contract(config) is None:
        raise ValueError("nvfp4_bf16_last_layers with quartet2 requires explicit ablation selectors")
    schedule = {key: config[key] for key in SCHEDULE_FIELDS if key in config}
    if schedule:
        if config.get("lr_schedule", "cosine") not in ("cosine", "wsd"):
            raise ValueError("lr_schedule must be cosine or wsd")
        wsd = config.get("lr_schedule") == "wsd"
        if wsd != ("lr_wsd_decay_fraction" in config) or wsd != ("lr_wsd_decay_style" in config):
            raise ValueError("WSD schedule requires lr_wsd_decay_fraction and lr_wsd_decay_style")
        if wsd and (isinstance(config["lr_wsd_decay_fraction"], bool)
                    or not isinstance(config["lr_wsd_decay_fraction"], (int, float))
                    or not 0 < config["lr_wsd_decay_fraction"] <= .5
                    or config["lr_wsd_decay_style"] not in ("linear", "minus_sqrt", "cosine")):
            raise ValueError("WSD decay fraction must be in (0, 0.5] and style linear, minus_sqrt or cosine")
        if "min_lr_ratio" in config and (isinstance(config["min_lr_ratio"], bool)
                                         or not isinstance(config["min_lr_ratio"], (int, float))
                                         or not math.isfinite(config["min_lr_ratio"])
                                         or not 0 <= config["min_lr_ratio"] <= .1):
            raise ValueError("min_lr_ratio must be a finite value in [0, 0.1]")
        if "peak_lr" in config and (isinstance(config["peak_lr"], bool)
                                    or not isinstance(config["peak_lr"], (int, float))
                                    or not math.isfinite(config["peak_lr"])
                                    or not 0 < config["peak_lr"] <= 1e-2):
            raise ValueError("peak_lr must be a finite value in (0, 1e-2]")
    branch = decay_branch(config)
    if branch is not None:
        budget = training_budget(config)
        if (config.get("lr_schedule") != "wsd"
                or branch["step"] % config["checkpoint_interval"]
                or branch["step"] > budget["train_updates"] - wsd_decay_updates(config, budget["train_updates"])
                or branch["step"] >= budget["stop_updates"]):
            raise ValueError("decay_branch step must lie at a checkpoint at or before WSD decay start")
    w_branch = warmup_branch(config)
    if w_branch is not None and branch is not None:
        raise ValueError("cannot combine warmup_branch and decay_branch in the same config")
    if "diagnostics_interval" in config and (type(config["diagnostics_interval"]) is not int
                                             or config["diagnostics_interval"] < 3):
        raise ValueError("diagnostics_interval must be an integer >= 3")
    if "heldout_panels" in config or "heldout_panels_sha256" in config:
        sha = config.get("heldout_panels_sha256")
        if (not isinstance(config.get("heldout_panels"), str) or not config["heldout_panels"]
                or (sha is not None and (not isinstance(sha, str) or len(sha) != 64
                                         or any(c not in "0123456789abcdef" for c in sha)))):
            raise ValueError("heldout_panels must be a path string (with optional 64-hex SHA256)")


def build_config(config, run_dir, phase, resume_from=None):
    import torch
    from megatron.bridge.recipes.common import _pretrain_common
    from megatron.bridge.training.config import MockGPTDatasetConfig
    from .models import build_provider, get_spec
    from .optimizer import SETTINGS, configure

    spec = get_spec(config["model"])
    cfg = _pretrain_common()
    torch.backends.cudnn.enabled = False
    layers = config.get("nvfp4_bf16_last_layers", 0)
    cfg.model = build_provider(spec, config["sequence_length"], config["precision"], bf16_last_layers=layers)
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"
    cfg.model.gradient_accumulation_fusion = True
    cfg.model.cuda_graph_impl = "none"
    cfg.model.recompute_granularity = None
    cfg.model.use_te_rng_tracker = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.ddp.use_megatron_fsdp = False
    cfg.rng.seed, cfg.rng.te_rng_tracker = config["seed"], False
    real = "dataset_manifest" in config and "tokens_per_parameter" in config
    horizon = training_budget(config)["train_updates"] if real else config["warmup_updates"] + config["measured_updates"]
    cfg.train.train_iters = horizon
    cfg.train.micro_batch_size = config["micro_batch_size"]
    cfg.train.global_batch_size = config["global_batch_size"]
    cfg.train.exit_interval = None
    cfg.train.check_optimizer_step_success = True
    cfg.train.skip_sync_grad_norm_across_mp = False
    cfg.scheduler.lr_warmup_iters = min(config["lr_warmup_updates"], horizon) if real else min(10, config["warmup_updates"])
    cfg.scheduler.lr_warmup_fraction = None
    cfg.scheduler.lr_decay_iters, cfg.scheduler.lr_decay_style = horizon, "cosine"
    if config.get("lr_schedule") == "wsd":
        cfg.scheduler.lr_decay_style = "WSD"
        cfg.scheduler.lr_wsd_decay_style = config["lr_wsd_decay_style"]
        cfg.scheduler.lr_wsd_decay_iters = wsd_decay_updates(config, horizon)
    if decay_branch(config) is not None:
        cfg.scheduler.override_opt_param_scheduler = True
    cfg.tokenizer.tokenizer_type, cfg.tokenizer.tokenizer_model = "NullTokenizer", None
    cfg.tokenizer.vocab_size, cfg.tokenizer.use_tokenizer_vocab_size = spec.vocab_size, False
    cfg.dataset = MockGPTDatasetConfig(seq_length=config["sequence_length"], random_seed=config["seed"],
        num_workers=0, reset_position_ids=False, reset_attention_mask=False, eod_mask_loss=False,
        create_attention_mask=False)
    cfg.dataset.dataloader_type = "single"
    cfg.validation.eval_iters = cfg.validation.eval_interval = 0
    save_ckpts = phase == "train"
    cfg.checkpoint.save = str(run_dir / "checkpoints") if save_ckpts else None
    cfg.checkpoint.load = str(resume_from / "checkpoints") if resume_from is not None else None
    cfg.checkpoint.ckpt_step = saved_checkpoint_step(resume_from, config) if resume_from else None
    cfg.checkpoint.save_interval = config["checkpoint_interval"] if save_ckpts else horizon
    cfg.checkpoint.async_save = False
    cfg.checkpoint.save_optim = cfg.checkpoint.load_optim = True
    cfg.checkpoint.save_rng = cfg.checkpoint.load_rng = True
    cfg.checkpoint.finetune = False
    cfg.checkpoint.pretrained_checkpoint = None
    cfg.checkpoint.ckpt_format = "torch_dist"
    cfg.logger.log_interval = horizon
    cfg.logger.log_throughput = cfg.logger.log_throughput_to_tensorboard = False
    cfg.logger.tensorboard_dir = None
    cfg.logger.wandb_project = cfg.logger.wandb_entity = cfg.logger.wandb_exp_name = None
    cfg.logger.save_config_filepath = str(run_dir / "resolved-config.yaml")
    cfg.rerun_state_machine.check_for_nan_in_loss = True
    cfg.rerun_state_machine.check_for_spiky_loss = False
    cfg.rerun_state_machine.rerun_mode = "disabled"
    peak = config.get("peak_lr")
    min_lr = ((peak or SETTINGS["lr"]) * config["min_lr_ratio"] if "min_lr_ratio" in config else
              peak * SETTINGS["min_lr"] / SETTINGS["lr"] if peak is not None else None)
    cfg = configure(cfg, spec, config["precision"], optimizer=config.get("optimizer", "muon"),
                    bf16_last_layers=layers, min_lr=min_lr, lr=peak)
    cfg.ddp.check_for_nan_in_grad = False
    return cfg


def native_model(context):
    native = context.model[0]
    while hasattr(native, "module"):
        native = native.module
    return native


@contextmanager
def bounded_failure_cleanup(module, seconds=FAILURE_EXIT_SECONDS):
    original = getattr(module, "_cleanup_after_pretrain_failure", None)
    if original is None:
        yield
        return

    @wraps(original)
    def cleanup(*args, **kwargs):
        if not isinstance(sys.exc_info()[1], SystemExit):
            faulthandler.dump_traceback_later(seconds, exit=True)
        return original(*args, **kwargs)
    module._cleanup_after_pretrain_failure = cleanup
    try:
        yield
    finally:
        module._cleanup_after_pretrain_failure = original


class Forward:
    def __init__(self, track):
        self.track, self.batch_hashes = track, []

    def __call__(self, state, data_iterator, model, return_schedule_plan=False):
        from megatron.bridge.training.gpt_step import forward_step
        if not self.track:
            return forward_step(state, data_iterator, model, return_schedule_plan)
        raw = next(data_iterator)
        self.batch_hashes.append(fingerprint({key: raw[key] for key in ("tokens", "labels")}))
        return forward_step(state, iter([raw]), model, return_schedule_plan)


class Evidence:
    def __init__(self, config, run_dir, phase, forward, resume_from):
        self.config, self.run_dir, self.phase = config, run_dir, phase
        self.forward, self.resume_from = forward, resume_from
        self.rank = int(os.environ["RANK"])
        self.directory = run_dir / f"rank-{self.rank:04d}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.rows, self.measured_rows, self.proof = [], [], None
        self.window_started = self.window_seconds = None
        self.setup_rng = None
        self.linear_adapter = None
        self.linear_proof_pending = False
        self.loss_adapter = None
        self.conv_adapter = None
        self.split_adapter = None
        self.saved_step = None
        self.context = None

    def throughput_metadata(self):
        return {key: adapter.evidence() if adapter is not None else {"mode": "stock"}
                for key, adapter in (("throughput_loss", self.loss_adapter),
                                     ("throughput_conv", self.conv_adapter),
                                     ("throughput_gdn_split", self.split_adapter))}

    def _start_throughput_update(self):
        self.loss_calls_at_start = self.loss_adapter.evidence()["calls"] if self.loss_adapter is not None else 0
        for adapter in (self.conv_adapter, self.split_adapter):
            if adapter is not None:
                adapter.reset_counts()

    def _finish_throughput_update(self):
        from .models import get_spec
        microbatch, sequence = self.config["micro_batch_size"], self.config["sequence_length"]
        microbatches = self.config["global_batch_size"] // (data_parallel_size(self.config) * microbatch)
        expected = get_spec(self.config["model"]).layer_types.count("linear_attention") * microbatches
        rows = {}
        if self.loss_adapter is not None:
            counts = self.loss_adapter.evidence()
            calls = counts["calls"] - self.loss_calls_at_start
            if calls != microbatches:
                raise RuntimeError("CE overwrite did not cover every training microbatch")
            rows["throughput_loss"] = {"mode": "ce_overwrite", "calls": calls,
                                       "expected_calls": microbatches,
                                       "max_reused_bytes": counts["max_reused_bytes"]}
        sections = get_spec(self.config["model"]).gdn_feature_sections
        projection = sum(sections)
        for key, adapter, width in (("throughput_conv", self.conv_adapter, sections[0]),
                                    ("throughput_gdn_split", self.split_adapter, projection)):
            if adapter is None:
                continue
            counts = adapter.evidence()
            shape, strides = (microbatch, sequence, width), (projection, microbatch * projection, 1)
            geometry = str((shape, strides, "torch.bfloat16")) if key == "throughput_conv" else str((shape, strides))
            if counts["calls"] != expected or counts["calls_by_geometry"] != {geometry: expected}:
                raise RuntimeError(f"{key} did not cover every GDN layer/microbatch")
            rows[key] = {"mode": counts["mode"], "calls": counts["calls"], "expected_calls": expected}
        return rows

    def snapshot(self, context, *, require_gradients=False):
        from .models import get_spec
        from .optimizer import actual_optimizer_audit
        audit, masters = actual_optimizer_audit(context, get_spec(self.config["model"]),
            require_state=int(context.state.train_state.step) > 0, require_gradients=require_gradients)
        state = state_snapshot(context, masters)
        if quartet_ablation_contract(self.config) is not None:
            state["quartet2_ablation"] = self.linear_adapter.snapshot()
        return audit, state

    def on_data_init_start(self, context):
        import torch
        from .models import bf16_modules, get_spec, validate_provider
        from .optimizer import validate_config as validate_opt_config

        cfg, spec = context.state.cfg, get_spec(self.config["model"])
        self.context = context
        validate_provider(cfg.model, spec, self.config["precision"])
        validate_opt_config(cfg, spec, self.config["precision"], optimizer=self.config.get("optimizer", "muon"))
        ranks = data_parallel_size(self.config)
        if torch.distributed.get_world_size() != ranks or cfg.data_parallel_size != ranks:
            raise RuntimeError(f"expected {ranks} data-parallel ranks")
        if self.config["precision"] == "nvfp4" and torch.cuda.get_device_capability() != (10, 0):
            raise RuntimeError("NVFP4 training requires an NVIDIA Blackwell (sm_100a, compute capability 10.0) GPU")
        self.scheduler = context.scheduler
        self.start_step = int(context.state.train_state.step)
        expected = saved_checkpoint_step(self.resume_from, self.config) if self.resume_from is not None else 0
        if self.start_step != expected:
            raise RuntimeError("unexpected restored training step")
        ablation = quartet_ablation_contract(self.config)
        w_branch = warmup_branch(self.config, self.resume_from) if self.resume_from is not None else None
        if ablation is not None:
            self.linear_adapter.bind(context, model_name=self.config["model"], rank=self.rank,
                directory=self.directory, resume_from=None if w_branch is not None else self.resume_from,
                expected_step=0 if w_branch is not None else expected)
            if w_branch is not None:
                self.linear_adapter.set_initial_step(expected)
        audit, initial = self.snapshot(context)
        atomic_json(self.directory / "initial-state.json", initial)
        if len(set(gather(fingerprint(initial["model"])))) != 1:
            raise RuntimeError("data-parallel model initializations differ across ranks")
        if hasattr(self.forward, "set_consumed_samples"):
            self.forward.set_consumed_samples(int(context.state.train_state.consumed_train_samples))
        if "dataset_manifest" in self.config:
            initial_cursor = self.forward.loader.state_dict()
            atomic_json(self.directory / "initial-data-cursor.json", initial_cursor)
        if self.resume_from is not None:
            validate_throughput_checkpoint(self.resume_from / f"rank-{self.rank:04d}",
                                           expected, self.rank, self.config)
            previous = json.loads((self.resume_from / f"rank-{self.rank:04d}" /
                                   f"checkpoint-{expected:04d}.json").read_text())
            compared_initial = dict(initial)
            if w_branch is not None:
                if "quartet2_ablation" in previous:
                    raise ValueError("warm-up branch parent already contains ablation state")
                compared_initial.pop("quartet2_ablation", None)
            d_branch = decay_branch(self.config, self.resume_from)
            if d_branch is not None:
                horizon = training_budget(self.config)["train_updates"] * self.config["global_batch_size"]
                saved, restored = previous.pop("scheduler"), compared_initial.pop("scheduler")
                if (saved.get("wd_incr_style") != "constant" or saved.get("start_wd") != saved.get("end_wd")
                        or restored != {**saved, "lr_decay_steps": horizon, "wd_incr_steps": horizon}):
                    atomic_json(self.directory / "restore.json", {"passed": False})
                    raise RuntimeError("decay branch scheduler differs beyond its own horizon")
            if previous != compared_initial:
                atomic_json(self.directory / "restore.json", {"passed": False})
                raise RuntimeError("checkpoint full-state restoration differs")
            if "dataset_manifest" in self.config:
                saved_cursor = json.loads((self.resume_from / f"rank-{self.rank:04d}" /
                                           f"data-cursor-{expected:04d}.json").read_text())
                if saved_cursor != initial_cursor:
                    atomic_json(self.directory / "restore.json", {"passed": False})
                    raise RuntimeError("restored real-data cursor differs from checkpoint")
            atomic_json(self.directory / "restore.json", {"passed": True, "step": expected,
                **({"warmup_branch": True} if w_branch is not None else {}),
                **({"decay_branch": True, "lr_decay_steps": horizon} if d_branch is not None else {})})
        if self.linear_adapter is not None:
            if ablation is None:
                self.linear_adapter.bind(context, model_name=self.config["model"])
            self.expected_linear_modules = set(spec.hidden_linear_shapes()) - bf16_modules(spec, self.config)
            self.expected_linear_microbatches = self.config["global_batch_size"] // (ranks * self.config["micro_batch_size"])
            self.linear_metadata = {"selector": "quartet2",
                "backend": self.config.get("quartet2_backend", "optimized"),
                "settings": self.linear_adapter.settings,
                "build": self.linear_adapter.backend.build_info(),
                "hidden_projection_matrices": spec.hidden_matrix_count,
                "expected_calls_per_module": self.expected_linear_microbatches,
                **({"ablation": ablation} if ablation is not None else {})}
        versions = {}
        for name in ("torch", "transformer-engine", "megatron-core", "megatron-bridge",
                     "emerging-optimizers", "transformers", "flash-linear-attention", "causal-conv1d"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        atomic_json(self.directory / "runtime.json", {"config": self.config, "phase": self.phase,
            "rank": self.rank, "world_size": ranks, "device": torch.cuda.get_device_name(),
            "versions": versions, "optimizer_audit": audit, **self.throughput_metadata(),
            **({"linear_quantization": self.linear_metadata} if self.linear_adapter is not None else {})})
        self.setup_rng = preserve_rng()
        self.setup_rng.__enter__()

    def on_train_step_start(self, context):
        import torch
        step = int(context.state.train_state.step) + 1
        self.forward.batch_hashes.clear()
        self._start_throughput_update()
        prove = self.phase != "benchmark" and step == self.start_step + 1
        self.linear_proof_pending = self.linear_adapter is not None and prove
        if self.linear_adapter is not None:
            self.linear_adapter.set_proof_enabled(self.linear_proof_pending)
            self.linear_adapter.reset_counts()
        if prove:
            from .models import bf16_modules, get_spec
            spec = get_spec(self.config["model"])
            kept = bf16_modules(spec, self.config)
            if self.linear_adapter is None or kept:
                from .precision import PrecisionProof
                self.proof = PrecisionProof(context, spec, self.config["precision"], bf16_modules=kept,
                    adapter_types=() if self.linear_adapter is None else (self.linear_adapter.carrier_type,))
                self.proof.install()
        if self.phase == "benchmark" and step == self.config["warmup_updates"] + 1:
            torch.cuda.synchronize()
            torch.distributed.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.window_started = time.perf_counter()
        if self.phase != "benchmark":
            torch.cuda.synchronize()
        self.started = time.perf_counter()
        if quartet_ablation_contract(self.config) is not None:
            self.linear_adapter.begin_update()

    def on_train_step_end(self, context):
        import torch
        if quartet_ablation_contract(self.config) is not None:
            self.linear_adapter.end_update(context)
        if self.phase != "benchmark":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.started
        step = int(context.state.train_state.step) + 1
        skipped = bool(context.skipped_iter)
        losses = {k: v.detach() for k, v in context.loss_dict.items()}
        grad_norm = context.grad_norm.detach() if torch.is_tensor(context.grad_norm) else context.grad_norm
        if skipped:
            raise RuntimeError("skipped optimizer update")
        row = {"step": step, "seconds": elapsed, "losses": losses, "grad_norm": grad_norm, "skipped": skipped}
        row.update(self._finish_throughput_update())
        if self.linear_adapter is not None:
            counts = self.linear_adapter.evidence()
            modules = counts.get("module_calls", {})
            expected = len(self.expected_linear_modules) * self.expected_linear_microbatches
            if (counts.get("hidden_projection_matrices") != len(self.expected_linear_modules)
                    or set(modules) != self.expected_linear_modules
                    or any(counts.get(phase + "_calls") != expected for phase in ("fprop", "dgrad", "wgrad"))
                    or any(calls.get(phase) != self.expected_linear_microbatches
                           for calls in modules.values() for phase in ("fprop", "dgrad", "wgrad"))):
                raise RuntimeError("NVFP4 forward/Dgrad/Wgrad coverage is incomplete")
            row["linear_quantization"] = counts
        if self.phase != "benchmark":
            expected = self.config["global_batch_size"] // (data_parallel_size(self.config) * self.config["micro_batch_size"])
            if len(self.forward.batch_hashes) != expected:
                raise RuntimeError("unexpected gradient accumulation count")
            row["batch_hashes"] = list(self.forward.batch_hashes)
        self.rows.append(row)
        if self.phase == "benchmark" and step > self.config["warmup_updates"]:
            self.measured_rows.append(row)
            if step == self.config["warmup_updates"] + self.config["measured_updates"]:
                torch.cuda.synchronize()
                torch.distributed.barrier()
                torch.cuda.synchronize()
                self.window_seconds = time.perf_counter() - self.window_started
                self.memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                               "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        layers = None
        if self.proof is not None:
            try:
                layers = self.proof.finish()
            except RuntimeError as error:
                if hasattr(error, "evidence"):
                    atomic_json(self.directory / "precision.json", error.evidence)
                raise
            finally:
                self.proof = None
            if not self.linear_proof_pending:
                atomic_json(self.directory / "precision.json", layers)
        if self.linear_proof_pending:
            try:
                proof = self.linear_adapter.precision_proof(
                    expected_calls_per_module=self.expected_linear_microbatches)
                if proof.get("passed") is not True:
                    raise RuntimeError("NVFP4 precision verification failed")
                atomic_json(self.directory / "precision.json",
                            proof if layers is None else {**proof, "bf16_final_layers": layers})
            except RuntimeError as error:
                if hasattr(error, "evidence"):
                    atomic_json(self.directory / "precision.json", error.evidence)
                raise
            finally:
                self.linear_adapter.set_proof_enabled(False)
                self.linear_proof_pending = False

    def on_checkpoint_save(self, context):
        context.scheduler = self.scheduler
        if quartet_ablation_contract(self.config) is not None:
            self.linear_adapter.save_checkpoint(int(context.state.train_state.step))
        _, state = self.snapshot(context)
        atomic_json(self.directory / f"checkpoint-{state['step']:04d}.json", state)
        if "dataset_manifest" in self.config:
            atomic_json(self.directory / f"data-cursor-{state['step']:04d}.json",
                        self.forward.loader.state_dict())
        contract = throughput_contract(self.config)
        if contract is not None:
            atomic_json(self.directory / f"throughput-checkpoint-{state['step']:04d}.json",
                        {"schema_version": 1, "step": state["step"], "rank": self.rank, "contract": contract})
        self.saved_step = state["step"]

    def on_train_end(self, context):
        stop = self.config["warmup_updates"] + self.config["measured_updates"]
        if int(context.state.train_state.step) != stop or len(self.rows) != stop - self.start_step:
            raise RuntimeError("incomplete benchmark stage")
        for row in self.rows:
            row["losses"] = {k: float(v) for k, v in row["losses"].items()}
            row["grad_norm"] = float(row["grad_norm"])
            if not all(math.isfinite(v) for v in [*row["losses"].values(), row["grad_norm"]]):
                raise RuntimeError("nonfinite optimizer update")
        audit, final = self.snapshot(context, require_gradients=True)
        atomic_json(self.directory / "final-state.json", final)
        atomic_json(self.directory / "updates.json", self.rows)
        result = {"passed": True, "phase": self.phase, "config": self.config,
                  "rank": self.rank, "start_step": self.start_step, "stop_step": stop,
                  "optimizer_audit": audit, **self.throughput_metadata(),
                  **({"linear_quantization": self.linear_metadata} if self.linear_adapter is not None else {}),
                  "measured_rows": self.measured_rows, "window_seconds": self.window_seconds, "memory": self.memory}
        ranks = gather(result)
        atomic_json(self.directory / "complete.json", result)
        if self.rank == 0:
            summary = timing_summary(ranks, self.config)
            atomic_json(self.run_dir / "complete.json", {"config": self.config, "phase": self.phase,
                                                         "ranks": ranks, **summary})


class TrainingEvidence(Evidence):
    def __init__(self, config, run_dir, forward, resume_from, manifest, stop_unix=None):
        super().__init__(config, run_dir, "train", forward, resume_from)
        self.manifest = manifest
        self.stop_unix = stop_unix
        self.budget = training_budget(config)
        self.accepted_updates = 0
        self.evaluations, self.heldout_evaluations = {}, {}
        self.heldout = None
        self.weight_monitor = self.operand_monitor = None
        self.read_ahead_seconds = None
        if "heldout_panels" in config:
            from .heldout import load
            self.heldout = load(config["heldout_panels"], config["model"], config.get("heldout_panels_sha256"))
            if self.heldout["tokenizer_sha256"] != manifest["tokenizer"]["sha256"]:
                raise ValueError("held-out panels and training data use different tokenizers")

    def panels(self, step):
        if getattr(self, "heldout", None) is None:
            return ()
        return ("inrun", "final") if step == self.budget["stop_updates"] else ("inrun",)

    def evaluation(self, context, step):
        from .data import evaluate
        linear_before = self.linear_adapter.evidence() if self.linear_adapter is not None else None
        throughput_adapters = [adapter for adapter in
            (getattr(self, "conv_adapter", None), getattr(self, "split_adapter", None)) if adapter is not None]
        throughput_before = [(adapter.evidence()["calls"], adapter.evidence()["calls_by_geometry"])
                             for adapter in throughput_adapters]
        with ExitStack() as evaluation_dispatch:
            for adapter in throughput_adapters:
                evaluation_dispatch.enter_context(adapter.disabled())
            result = evaluate(context, self.manifest, self.config, self.rank,
                              sequences=self.config["validation_sequences"])
            heldout = {name: evaluate(context, self.manifest, self.config, self.rank, panel=(self.heldout, name))
                       for name in self.panels(step)}
        throughput_after = [(adapter.evidence()["calls"], adapter.evidence()["calls_by_geometry"])
                            for adapter in throughput_adapters]
        if throughput_after != throughput_before:
            raise RuntimeError("BF16 validation invoked a training GDN throughput helper")
        if self.linear_adapter is not None and self.linear_adapter.evidence() != linear_before:
            raise RuntimeError("BF16 validation invoked the NVFP4 linear adapter")
        self.evaluations[str(step)] = result
        atomic_json(self.directory / f"validation-{step:04d}.json", result)
        for name, value in heldout.items():
            self.heldout_evaluations.setdefault(name, {})[str(step)] = {key: value[key] for key in ("mean_ce", "seconds")}
            atomic_json(self.directory / f"heldout-{name}-{step:04d}.json", value)

    def on_data_init_start(self, context):
        super().on_data_init_start(context)
        if self.start_step > self.budget["stop_updates"]:
            raise RuntimeError("checkpoint exceeds this training stop")
        if "diagnostics_interval" in self.config:
            import torch
            from .diagnostics import OperandMonitor, WeightMonitor
            from .models import get_spec
            native = native_model(context)
            hidden = get_spec(self.config["model"]).hidden_linear_shapes()
            modules = {bare_name(name): module for name, module in native.named_modules() if bare_name(name) in hidden}
            if set(modules) != set(hidden):
                raise RuntimeError("missing hidden linears for diagnostics monitors")
            self.weight_monitor = WeightMonitor(modules, self.config["diagnostics_interval"],
                                                self.directory / "diagnostics", self.rank,
                                                torch.distributed.get_world_size())
            self.operand_monitor = OperandMonitor(modules, self.config["diagnostics_interval"],
                                                  self.directory / "diagnostics", self.rank)
        self.evaluation(context, self.start_step)
        import torch
        torch.cuda.reset_peak_memory_stats()

    def on_train_step_start(self, context):
        self.forward.sequence_ids.clear()
        self.forward.read_seconds, self.forward.microbatch_started = 0., []
        self.update_lrs = [float(group["lr"]) for group in context.optimizer.param_groups]
        super().on_train_step_start(context)
        if self.operand_monitor is not None:
            self.operand_monitor.before_update(int(context.state.train_state.step) + 1)

    def on_train_step_end(self, context):
        super().on_train_step_end(context)
        row = self.rows.pop()
        row["losses"] = {key: float(value) for key, value in row["losses"].items()}
        row["grad_norm"] = float(row["grad_norm"])
        finite = all(math.isfinite(value) for value in [*row["losses"].values(), row["grad_norm"]])
        if not finite:
            values = {"step": row["step"], "grad_norm": repr(row["grad_norm"]),
                      "losses": {key: repr(value) for key, value in row["losses"].items()}}
            atomic_json(self.directory / f"nonfinite-update-{row['step']:07d}.json", values)
            raise RuntimeError(f"nonfinite training update: {values}")
        row["sequence_ids"] = list(self.forward.sequence_ids)
        row["data_seconds"] = self.forward.read_seconds
        if self.read_ahead_seconds is not None:
            row["read_ahead_seconds"], self.read_ahead_seconds = self.read_ahead_seconds, None
        row["microbatch_offsets"] = [round(started - self.started, 3) for started in self.forward.microbatch_started]
        row["lrs"] = self.update_lrs
        row["loss_tokens"] = row["step"] * self.budget["tokens_per_update"]
        with (self.directory / "updates.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self.accepted_updates += 1
        self.last_update = row
        step = row["step"]
        if self.weight_monitor is not None:
            self.weight_monitor.after_update(step)
        if self.operand_monitor is not None:
            self.operand_monitor.after_update(step)
        if step % self.config["validation_interval"] == 0 or step == self.budget["stop_updates"]:
            self.evaluation(context, step)
        if step % self.config["checkpoint_interval"] == 0 and step < self.budget["stop_updates"]:
            started = time.perf_counter()
            self.forward.loader.read_ahead(READ_AHEAD_UPDATES)
            self.read_ahead_seconds = time.perf_counter() - started
        if step == self.budget["stop_updates"] and self.stop_unix is not None:
            context.state.cfg.train.exit_duration_in_mins = None

    def stopped_before_limit(self):
        step = (getattr(self, "last_update", None) or {}).get("step")
        if (self.stop_unix is None or time.time() < self.stop_unix or step is None or step != self.saved_step
                or step >= self.budget["stop_updates"] or self.accepted_updates != step - self.start_step):
            return False
        record = {"phase": "train", "reason": "time limit", "step": step, "stop_unix": self.stop_unix,
                  "start_step": self.start_step, "accepted_updates": self.accepted_updates, "config": self.config}
        atomic_json(self.directory / "stopped.json", {**record, "rank": self.rank})
        if self.rank == 0:
            atomic_json(self.run_dir / "stopped.json", record)
        return True

    def on_train_end(self, context):
        import torch
        stop = self.budget["stop_updates"]
        if int(context.state.train_state.step) != stop or self.accepted_updates != stop - self.start_step:
            raise RuntimeError("training stopped before its declared token budget")
        context.scheduler = self.scheduler
        audit, final = self.snapshot(context, require_gradients=self.accepted_updates > 0)
        atomic_json(self.directory / "final-state.json", final)
        result = {"passed": True, "phase": "train", "config": self.config, "rank": self.rank,
                  "start_step": self.start_step, "stop_step": stop, "budget": self.budget,
                  "accepted_updates": self.accepted_updates, "last_update": getattr(self, "last_update", None),
                  "validation": self.evaluations, "optimizer_audit": audit,
                  **({"heldout": {"manifest_sha256": self.heldout["manifest_sha256"], "panels": self.heldout["panels"],
                                  "evaluations": self.heldout_evaluations}} if self.heldout is not None else {}),
                  **self.throughput_metadata(),
                  **({"linear_quantization": self.linear_metadata} if self.linear_adapter is not None else {}),
                  "dataset_manifest_sha256": self.manifest["manifest_sha256"],
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        ranks = gather(result)
        atomic_json(self.directory / "complete.json", result)
        if self.rank == 0:
            atomic_json(self.run_dir / "complete.json", {"passed": True, "phase": "train",
                "config": self.config, "budget": self.budget, "ranks": ranks})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("benchmark", "train"), default="train")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--stop-unix", type=float, help="train: save and stop after the first update past this time")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    validate_config(config)
    if args.stop_unix is not None and args.phase != "train":
        parser.error("only train accepts --stop-unix")
    if args.resume_from is not None and args.phase != "train":
        parser.error("only train accepts --resume-from")
    if args.phase == "train" and "dataset_manifest" not in config:
        parser.error("train requires dataset_manifest in config")
    if int(os.environ.get("WORLD_SIZE", 0)) != world_size(config):
        parser.error(f"launch with torchrun --nproc-per-node={world_size(config)}")
    from .optimizer import apply_normalization_kernels
    apply_normalization_kernels(config)
    cfg = build_config(config, args.run_dir, args.phase, args.resume_from)
    manifest = None
    if "dataset_manifest" in config:
        from .data import RealForward, validate_manifest
        manifest = validate_manifest(config["dataset_manifest"], config["model"],
                                     expected_sha256=config.get("dataset_manifest_sha256"))
        stop = (training_budget(config)["stop_updates"] if args.phase == "train"
                else config["warmup_updates"] + config["measured_updates"])
        forward = RealForward(manifest, config, int(os.environ["RANK"]), train_steps=stop)
    else:
        forward = Forward(track=False)
    evidence = (TrainingEvidence(config, args.run_dir, forward, args.resume_from, manifest, stop_unix=args.stop_unix)
                if args.phase == "train" else Evidence(config, args.run_dir, args.phase, forward, args.resume_from))
    module = importlib.import_module("megatron.bridge.training.pretrain")
    original_setup = module.setup

    @wraps(original_setup)
    def setup(*a, **kw):
        try:
            result = original_setup(*a, **kw)
            result.state.cfg.train.train_iters = (training_budget(config)["stop_updates"] if args.phase == "train"
                else config["warmup_updates"] + config["measured_updates"])
            result.state.train_state.do_valid = False
            if args.stop_unix is not None:
                result.state.cfg.train.exit_duration_in_mins = max(args.stop_unix - result.state.start_time, 1.) / 60
            return result
        finally:
            if evidence.setup_rng is not None:
                evidence.setup_rng.__exit__(None, None, None)
                evidence.setup_rng = None

    linear_runtime = nullcontext()
    if config.get("linear_quantization", "stock") == "quartet2":
        if quartet_ablation_contract(config) is not None:
            from .ablation import quartet2_ablation_runtime
            linear_runtime = quartet2_ablation_runtime(
                weight_fit=config.get("quartet2_weight_fit", "stock"),
                backward=config.get("quartet2_backward", "both_eden"),
                backend=config.get("quartet2_backend", "optimized"),
                forward=config.get("quartet2_forward", "four_six"),
                weight_cache=config.get("quartet2_weight_cache", "per_forward"))
        else:
            from .quartet2 import quartet2_runtime
            linear_runtime = quartet2_runtime(True, backend=config.get("quartet2_backend", "optimized"))
    selected_throughput = throughput_selection(config)
    loss_runtime = nullcontext()
    if selected_throughput["throughput_loss"] == "ce_overwrite":
        from .throughput_loss import throughput_loss_runtime
        loss_runtime = throughput_loss_runtime("ce_overwrite")
    conv_runtime_context = nullcontext()
    if selected_throughput["throughput_conv"] == "mix":
        from .models import get_spec
        from .throughput_conv import conv_runtime
        conv_runtime_context = conv_runtime("mix", channels=get_spec(config["model"]).gdn_feature_sections[0])
    split_runtime_context = nullcontext()
    if selected_throughput["throughput_gdn_split"] == "time_major":
        from .throughput_gdn_split import gdn_split_runtime
        split_runtime_context = gdn_split_runtime(config.get("throughput_gdn_split_block_size", 2048))
    capture = nullcontext()
    if args.phase == "train" and "capture_operands_dir" in config:
        from .experiments.common import capture_operands
        capture = capture_operands(config["capture_operands_dir"], anchor=evidence.start_step, rank=evidence.rank)

    module.setup = setup
    try:
        from .optimizer import optimizer_runtime
        with optimizer_runtime(config.get("optimizer", "muon")), \
                linear_runtime as evidence.linear_adapter, loss_runtime as evidence.loss_adapter, \
                conv_runtime_context as evidence.conv_adapter, split_runtime_context as evidence.split_adapter, \
                capture, bounded_failure_cleanup(module):
            try:
                module.pretrain(config=cfg, forward_step_func=forward, callbacks=[evidence])
            except SystemExit:
                if not (args.stop_unix is not None and evidence.stopped_before_limit()):
                    raise
    finally:
        module.setup = original_setup
        if evidence.proof is not None:
            evidence.proof.close()
            evidence.proof = None
        if hasattr(forward, "close"):
            forward.close()


if __name__ == "__main__":
    main()
