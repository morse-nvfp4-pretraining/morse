"""Post-hoc gradient-bias and operand diagnostics of a saved training checkpoint (zero updates).

Restores a checkpoint through the training runtime and measures on a held-out global batch:
  1. Weight tails and near-boundary statistics.
  2. Exact BF16 backward reference gradient + per-linear operand battery.
  3. Quantized forward + exact BF16 backward (separating forward shift from backward error).
  4. K independent backward draws under the checkpoint's own NVFP4 recipe (gradient bias & variance).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from functools import wraps
import importlib
import json
import math
import os
from pathlib import Path
import time

from .evidence import atomic_json, bare_name, data_parallel_size, gather


class DiagnosticsComplete(Exception):
    """Raised once all checkpoint diagnostics have been written."""


class _Capture:
    def __init__(self, modules, selected, battery):
        self.modules, self.selected, self.battery = modules, selected, battery
        self.stack, self.saved, self.rows, self.handles, self.patches = [], {}, {}, [], []
        self.active, self.seconds = False, 0.

    def install(self):
        for name, module in self.modules.items():
            self.handles.append(module.register_forward_pre_hook(lambda _m, _a, name=name: self.stack.append(name)))
            self.handles.append(module.register_forward_hook(self._after(name), always_call=True))
        for path in ("transformer_engine.pytorch.module.linear", "transformer_engine.pytorch.module.layernorm_linear"):
            module = importlib.import_module(path)
            original = module.general_gemm

            @wraps(original)
            def observed(a, b, *args, original=original, **kwargs):
                if (self.active and not kwargs.get("grad", False) and kwargs.get("layout", "TN") == "TN"
                        and self.stack and self.stack[-1] in self.selected and self.stack[-1] not in self.saved):
                    self.saved[self.stack[-1]] = (b.detach(), a.detach())
                return original(a, b, *args, **kwargs)
            module.general_gemm = observed
            self.patches.append((module, original))

    def _after(self, name):
        def after(_module, _args, output):
            if self.stack and self.stack[-1] == name:
                self.stack.pop()
            if not self.active or name not in self.saved or name in self.rows:
                return
            tensor = output[0] if isinstance(output, tuple) else output

            def backward(gradient):
                import torch
                started = time.perf_counter()
                x, w = self.saved.pop(name)
                with torch.no_grad():
                    self.rows[name] = self.battery(x, w, gradient.detach())
                self.seconds += time.perf_counter() - started
            self.handles.append(tensor.register_hook(backward))
        return after

    def close(self):
        for module, original in self.patches:
            module.general_gemm = original
        for handle in self.handles:
            handle.remove()
        self.patches.clear()
        self.handles.clear()


@contextmanager
def _bf16_reference(native, adapters, linear_adapter):
    from .precision import bf16_graph
    with ExitStack() as stack:
        for adapter in adapters:
            stack.enter_context(adapter.disabled())
        if linear_adapter is not None and hasattr(linear_adapter, "stack"):
            def before(name, adapter=linear_adapter):
                adapter.sequence += 1
                adapter.stack.append({"name": name, "ticket": adapter.sequence, "train": False})
            linear_adapter._before = before
            stack.callback(delattr, linear_adapter, "_before")
        stack.enter_context(bf16_graph(native))
        yield


@contextmanager
def _dequantized_backward():
    from dataclasses import replace
    from megatron.core import fp4_utils
    original = fp4_utils.get_fp4_recipe

    def recipe(config):
        return replace(original(config), backward_override="dequantized")
    fp4_utils.get_fp4_recipe = recipe
    try:
        yield
    finally:
        fp4_utils.get_fp4_recipe = original


@contextmanager
def _exact_linear_backward(adapter):
    import torch
    from .ablation import Bf16Payload, bf16_payload
    from .quartet2_native import decode
    encode, gemm = adapter._encode, adapter._gemm

    def exact_encode(quantizer, tensor):
        if quantizer.role != "grad_output":
            return encode(quantizer, tensor)
        record = adapter.active
        if record is None or record["name"] != quantizer.name or record["gradient"] or record["next"] != "dgrad":
            raise RuntimeError("exact backward: raw gradient out of order")
        matrix = tensor.reshape(adapter.tokens, adapter.shapes[quantizer.name][0]).contiguous()
        record["gradient"] += 1
        return adapter.carrier_type(adapter, quantizer.name, record["ticket"], "grad_output", tensor.shape,
                                    (bf16_payload(matrix),))

    def exact_gemm(original, symbol, a, b, args, kwargs):
        if not kwargs.get("grad", False):
            return gemm(original, symbol, a, b, args, kwargs)
        record, layout = adapter.active, kwargs.get("layout")
        phase = "dgrad" if layout == "NN" else "wgrad" if layout == "NT" else None
        if (record is None or phase is None or record["next"] != phase or record["gradient"] != 1
                or any(not isinstance(v, adapter.carrier_type) or v.ticket != record["ticket"] for v in (a, b))):
            raise RuntimeError("exact backward: GEMM order changed")
        saved = a.payloads[0]
        rows, columns = map(int, saved.original_shape)
        operand = saved.data if isinstance(saved, Bf16Payload) else decode(saved)[:rows, :columns].to(torch.bfloat16)
        result = original(operand.contiguous(), b.payloads[0].data, *args, **kwargs)
        name = record["name"]
        adapter.counts[name][phase] += 1
        if phase == "dgrad":
            record["next"] = "wgrad"
        else:
            adapter.accumulation[str(kwargs.get("accumulate")).lower()] += 1
            del adapter.pending[record["ticket"]]
            adapter.active = None
        return result

    own = {key: vars(adapter)[key] for key in ("_encode", "_gemm") if key in vars(adapter)}
    adapter._encode, adapter._gemm = exact_encode, exact_gemm
    try:
        yield
    finally:
        for key in ("_encode", "_gemm"):
            if key in own:
                setattr(adapter, key, own[key])
            else:
                delattr(adapter, key)


def _reset_adapter(adapter):
    for handle in adapter.output_handles.values():
        handle.remove()
    adapter.output_handles.clear()
    adapter.pending.clear()
    adapter.stack.clear()
    adapter.active = None


def _update_blocks(spec, hidden):
    def blocks(name, gradient):
        bare = name.removesuffix(".weight")
        if bare not in hidden or gradient.ndim != 2:
            return None
        if not bare.endswith("self_attention.linear_qkv"):
            return [gradient]
        sections = list(spec.qkv_split_shapes)
        grouped = gradient.reshape(spec.num_query_groups, sum(sections), gradient.shape[1])
        return [part.reshape(-1, gradient.shape[1]) for part in grouped.split(sections, dim=1)]
    return blocks


def _full_batch(ddp, native, batches, parameters, context):
    import torch
    world = torch.distributed.get_world_size()
    ddp.zero_grad_buffer()
    losses, first = [], None
    with context, ddp.no_sync():
        for index, (tokens, labels, positions) in enumerate(batches):
            losses_tokens = native(input_ids=tokens, position_ids=positions, attention_mask=None, labels=labels)
            loss = losses_tokens.float().mean()
            (loss / len(batches)).backward()
            losses.append(float(loss.detach()))
            if index == 0:
                first = {name: int((p.main_grad == 0).sum()) for name, p in parameters.items()}
    gradients = {}
    for name, p in parameters.items():
        g = p.main_grad.detach().float().clone()
        torch.distributed.all_reduce(g)
        gradients[name] = g / world
    ddp.zero_grad_buffer()
    ce = sum(sum(record) / len(record) for record in gather(losses)) / world
    return gradients, ce, first


def _logit_stats(native, tokens, positions):
    import torch
    with torch.no_grad():
        logits = native(input_ids=tokens[:1], position_ids=positions[:1], attention_mask=None)
        logits = logits.reshape(-1, logits.shape[-1])
        maxima, lse, std = [], [], []
        for part in logits.split(1024):
            part = part.float()
            maxima.append(part.abs().amax())
            lse.append(torch.logsumexp(part, -1).sum())
            std.append(part.std(-1).sum())
        count = logits.shape[0]
        return {"max_abs_logit": float(torch.stack(maxima).max()), "mean_logsumexp": float(torch.stack(lse).sum() / count),
                "mean_logit_std": float(torch.stack(std).sum() / count), "tokens": count}


def diagnose(evidence, context, step, output, *, sequences, draws, codes):
    import torch
    from . import diagnostics as d
    from .heldout import load
    from .models import data_spec, get_spec
    from .token_loader import TokenWindowLoader

    started = time.perf_counter()
    config, rank = evidence.config, evidence.rank
    world = torch.distributed.get_world_size()
    spec = get_spec(config["model"])
    ddp = context.model[0]
    native = ddp
    while hasattr(native, "module"):
        native = native.module
    device = next(native.parameters()).device
    hidden = spec.hidden_linear_shapes()
    modules = {bare_name(n): m for n, m in native.named_modules() if bare_name(n) in hidden}
    if set(modules) != set(hidden):
        raise RuntimeError("missing hidden linears for diagnostics")
    order = sorted(modules)
    mine = {name for index, name in enumerate(order) if index % world == rank}
    parameters = {bare_name(n): p for n, p in native.named_parameters() if p.requires_grad}
    lrs = [float(group["lr"]) for group in context.optimizer.param_groups]
    generator = torch.Generator(device=device).manual_seed(1009 * step + rank)

    timer = time.perf_counter()
    weights, code_payload = {}, {}
    with torch.no_grad():
        first = modules[sorted(mine)[0]].weight.detach()
        try:
            agreement = {"weight_1d": d.te_agreement(first), "weight_2d": d.te_agreement(first, two_d=True)}
        except Exception as error:
            agreement = {"error": repr(error)[:500]}
        for name in sorted(mine):
            w = modules[name].weight.detach().float()
            decode = d.nvfp4_decode_scales(w)
            weights[name] = {**{f"out_{k}": v for k, v in d.tensor_stats(w, channels_dim=0).items()},
                             **{f"in_{k}": v for k, v in d.tensor_stats(w, channels_dim=1).items() if k.startswith("channel")},
                             "nv25_near_boundary": d.near_boundary(w, decode)}
            if codes:
                code_payload[name] = {recipe: d.weight_codes(w, recipe).cpu() for recipe in d.RECIPES}
    if codes:
        torch.save(code_payload, output / f"codes-rank-{rank:04d}.pt")
    weight_seconds = time.perf_counter() - timer

    heldout = evidence.heldout or load(config["heldout_panels"], config["model"], config["heldout_panels_sha256"])
    if heldout["model"] != data_spec(config["model"]).name or heldout["sequence_length"] != config["sequence_length"]:
        raise ValueError("held-out panel and diagnostics contract differ")
    start = heldout["panels"]["final"]["start_window"]
    batches = []
    with TokenWindowLoader(heldout["path"], sequence_length=config["sequence_length"],
                           micro_batch_size=config["micro_batch_size"], global_batch_size=sequences,
                           data_parallel_size=world, data_parallel_rank=rank, vocab_size=spec.vocab_size,
                           start_token=start * (config["sequence_length"] + 1)) as loader:
        loader.require_steps(1)
        for microbatch in range(loader.accumulation_steps):
            batch = loader.batch(0, microbatch)
            tokens = batch.tokens.to(device)
            batches.append((tokens, batch.labels.to(device),
                            torch.arange(tokens.shape[1], device=device).unsqueeze(0).expand_as(tokens)))

    throughput = [a for a in (getattr(evidence, "conv_adapter", None), getattr(evidence, "split_adapter", None))
                  if a is not None]
    linear_adapter = getattr(evidence, "linear_adapter", None)

    timer = time.perf_counter()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    capture = _Capture(modules, mine, lambda x, w, dy: d.linear_battery(x, w, dy, draws=draws, generator=generator))
    capture.install()
    try:
        capture.active = True
        reference_context = _bf16_reference(native, throughput, linear_adapter)
        calls = {"count": 0}

        def first_only(*args, **kwargs):
            capture.active = calls["count"] == 0
            calls["count"] += 1
            return original_forward(*args, **kwargs)
        original_forward = native.forward
        native.forward = first_only
        try:
            reference, reference_ce, reference_first = _full_batch(ddp, native, batches, parameters, reference_context)
        finally:
            native.forward = original_forward
            capture.active = False
    finally:
        capture.close()
        torch.backends.cuda.matmul.allow_tf32 = tf32
    if set(capture.rows) != mine:
        raise RuntimeError("operand battery missed a hidden linear")
    battery_seconds = capture.seconds
    with _bf16_reference(native, throughput, linear_adapter):
        logits = _logit_stats(native, batches[0][0], batches[0][2])
    reference_seconds = time.perf_counter() - timer

    window = linear_adapter is not None and hasattr(linear_adapter, "begin_update")
    if window:
        linear_adapter.begin_update()
    blocks = _update_blocks(spec, hidden)

    split, split_error, exact = None, None, None
    if config["precision"] == "nvfp4":
        if linear_adapter is None:
            exact = _dequantized_backward
        elif hasattr(linear_adapter, "carrier_type"):
            exact = lambda: _exact_linear_backward(linear_adapter)
    if exact is not None:
        try:
            split_context = ExitStack()
            for adapter in throughput:
                split_context.enter_context(adapter.disabled())
            split_context.enter_context(exact())
            exact_backward, split_ce, _ = _full_batch(ddp, native, batches, parameters, split_context)
            shift = d.GradientMoments(reference, blocks)
            shift.add(exact_backward)
            split = {"moments": d.GradientMoments(exact_backward, blocks), "shift": shift, "ce": split_ce}
            del exact_backward
        except Exception as error:
            split_error = repr(error)[:500]
            ddp.zero_grad_buffer()
            if linear_adapter is not None:
                _reset_adapter(linear_adapter)

    timer = time.perf_counter()
    moments = d.GradientMoments(reference, blocks)
    own_ce, own_first = [], None
    own_draws = draws if config["precision"] == "nvfp4" else 1
    for _ in range(own_draws):
        own_context = ExitStack()
        for adapter in throughput:
            own_context.enter_context(adapter.disabled())
        gradients, ce, first = _full_batch(ddp, native, batches, parameters, own_context)
        moments.add(gradients)
        if split is not None:
            split["moments"].add(gradients)
        own_ce.append(ce)
        own_first = own_first or first
        del gradients
    if window:
        linear_adapter.update_active = False
        for cache in ("fit_calls", "fitted_cache", "forward_cache", "forward_calls", "statistics"):
            getattr(linear_adapter, cache).clear()
    own_seconds = time.perf_counter() - timer

    gradient_rows = {}
    for name in parameters:
        row = moments.metrics(name)
        numel = parameters[name].numel()
        row.update({"numel": numel, "first_microbatch_zero_frac": own_first[name] / numel,
                    "reference_first_microbatch_zero_frac": reference_first[name] / numel})
        gradient_rows[name] = row
    hidden_rows = {name: row for name, row in gradient_rows.items() if name.removesuffix(".weight") in hidden}
    split_rows = {"error": split_error} if split_error else None
    if split is not None:
        split_rows = {}
        for part in ("shift", "moments"):
            rows = {name: split[part].metrics(name) for name in parameters}
            hidden_part = {name: row for name, row in rows.items() if name.removesuffix(".weight") in hidden}
            split_rows["forward_shift" if part == "shift" else "backward_error"] = {
                "global_hidden": _mean(hidden_part.values()), "by_kind": d.aggregate(rows, d.module_kind),
                "by_layer": d.aggregate(hidden_part, d.layer_index)}
        split_rows["ce_dequantized_backward"] = split["ce"]
    battery = {}
    for record in gather(capture.rows):
        battery.update(record)
    weight_rows = {}
    for record in gather(weights):
        weight_rows.update(record)
    agreements = gather(agreement)
    if rank == 0:
        flat = {recipe: {name: _flatten(row[recipe]) for name, row in battery.items()} for recipe in d.RECIPES}
        operands = {name: _flatten(row["operands"]) for name, row in battery.items()}
        atomic_json(output / "diagnostics.json", _finite({
            "te_agreement": agreements,
            "schema": 1, "step": step, "lrs": lrs, "draws": own_draws, "battery_draws": draws,
            "sequences": sequences, "microbatches": len(batches), "panel": "final", "panel_start_window": start,
            "heldout_manifest_sha256": heldout["manifest_sha256"],
            "precision": config["precision"], "linear_quantization": config.get("linear_quantization", "stock"),
            "selectors": {k: v for k, v in config.items() if k.startswith("quartet2_")},
            "validation": {"default": evidence.evaluations.get(str(step), {}).get("mean_ce"),
                           **{name: values.get(str(step), {}).get("mean_ce")
                              for name, values in evidence.heldout_evaluations.items()}},
            "ce": {"bf16": reference_ce, "own": own_ce, "own_minus_bf16": sum(own_ce) / len(own_ce) - reference_ce},
            "logits_bf16": logits,
            "split": split_rows,
            "gradients": {"global_hidden": _mean(hidden_rows.values()),
                          "by_kind": d.aggregate(gradient_rows, d.module_kind),
                          "by_layer": d.aggregate(hidden_rows, d.layer_index),
                          "parameters": gradient_rows},
            "battery": {"global": {recipe: _mean(rows.values()) for recipe, rows in flat.items()},
                        "by_kind": {recipe: d.aggregate(rows, d.module_kind) for recipe, rows in flat.items()},
                        "by_layer": {recipe: d.aggregate(rows, d.layer_index) for recipe, rows in flat.items()},
                        "operands": {"global": _mean(operands.values()), "by_kind": d.aggregate(operands, d.module_kind),
                                     "by_layer": d.aggregate(operands, d.layer_index)},
                        "modules": battery},
            "weights": {"global": _mean(weight_rows.values()), "by_kind": d.aggregate(weight_rows, d.module_kind),
                        "by_layer": d.aggregate(weight_rows, d.layer_index), "modules": weight_rows},
            "codes_saved": codes,
            "seconds": {"weights": weight_seconds, "reference_and_battery": reference_seconds,
                        "battery": battery_seconds, "own_draws": own_seconds, "total": time.perf_counter() - started}}))


def _finite(value):
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _flatten(row, prefix=""):
    flat = {}
    for key, value in row.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[prefix + key] = value
    return flat


def _mean(rows):
    rows = list(rows)
    fields = {f for row in rows for f, v in row.items() if isinstance(v, (int, float)) and math.isfinite(v)}
    return {f: sum(r[f] for r in rows if isinstance(r.get(f), (int, float)) and math.isfinite(r[f]))
            / max(1, sum(isinstance(r.get(f), (int, float)) and math.isfinite(r[f]) for r in rows)) for f in sorted(fields)}


@contextmanager
def _overrides(runtime, stage, step, output, options):
    saved_step, saved_build, saved_evidence = runtime.saved_checkpoint_step, runtime.build_config, runtime.TrainingEvidence

    def checkpoint(directory, config=None):
        return step if Path(directory).resolve() == stage else saved_step(directory, config)

    def build(*args, **kwargs):
        cfg = saved_build(*args, **kwargs)
        cfg.checkpoint.save = None
        cfg.checkpoint.async_save = False
        return cfg

    class Diagnostics(saved_evidence):
        def panels(self, at):
            return ("inrun",) if self.heldout is not None else ()

        def on_data_init_start(self, context):
            super().on_data_init_start(context)
            diagnose(self, context, step, output, **options)
            raise DiagnosticsComplete

    runtime.saved_checkpoint_step, runtime.build_config, runtime.TrainingEvidence = checkpoint, build, Diagnostics
    try:
        yield
    finally:
        runtime.saved_checkpoint_step, runtime.build_config, runtime.TrainingEvidence = saved_step, saved_build, saved_evidence


def main(argv=None):
    from . import runtime
    from .heldout import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path, help="completed training stage directory")
    parser.add_argument("--step", required=True, type=int, help="saved checkpoint step")
    parser.add_argument("--heldout-panels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--sequences", type=int, default=256, help="held-out windows in the probe batch")
    parser.add_argument("--draws", type=int, default=8, help="independent backward draws (paper uses 8)")
    parser.add_argument("--codes", action="store_true", help="save forward weight codes")
    args = parser.parse_args(argv)
    stage, output = args.stage.resolve(), args.output.resolve()
    config = json.loads((stage / "complete.json").read_text())["config"]
    if int(os.environ.get("WORLD_SIZE", "0")) != data_parallel_size(config):
        parser.error("launch one torchrun rank per data-parallel rank of the stage")
    if args.draws < 2 or args.sequences % (data_parallel_size(config) * config["micro_batch_size"]):
        parser.error("need two or more draws and whole microbatches per rank")
    heldout = load(args.heldout_panels, config["model"])
    if int(os.environ["RANK"]) == 0:
        output.mkdir(parents=True)
        atomic_json(output / "source.json", {"stage": str(stage), "step": args.step, "sequences": args.sequences,
                                             "draws": args.draws, "heldout_manifest": heldout["manifest_path"]})
        atomic_json(output / "config.json", {**config, "heldout_panels": heldout["manifest_path"],
                                             "heldout_panels_sha256": heldout["manifest_sha256"]})
    while not (output / "config.json").is_file():
        time.sleep(.2)
    options = {"sequences": args.sequences, "draws": args.draws, "codes": args.codes}
    with _overrides(runtime, stage, args.step, output, options):
        try:
            runtime.main(["--config", str(output / "config.json"), "--run-dir", str(output / "run"),
                          "--phase", "train", "--resume-from", str(stage)])
        except DiagnosticsComplete:
            return
    raise RuntimeError("runtime returned without diagnosing the restored checkpoint")


if __name__ == "__main__":
    main()
