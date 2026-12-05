"""Zero-shot downstream evaluation of exported HF checkpoints (lm-evaluation-harness 0.4.13) and paired item bootstrap.

Subcommands:
  warm:  cache the 8 benchmark task datasets and verify offline reload.
  run:   verify HF export vs native held-out CE, then run the 8 zero-shot tasks on GPU.
  stats: compute paired item bootstrap accuracies, contrasts, 95% CIs, and McNemar SEs across labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import uuid

from .evidence import atomic_json
from .export_hf import GDN_GAIN
from .prepare_data import sha256

LM_EVAL = "0.4.13"
TASKS = {"arc_easy": "acc", "arc_challenge": "acc_norm", "hellaswag": "acc_norm", "piqa": "acc",
         "winogrande": "acc", "openbookqa": "acc_norm", "sciq": "acc", "lambada_openai": "acc"}
DOCUMENTS = {"arc_easy": 2376, "arc_challenge": 1172, "hellaswag": 10042, "piqa": 1838, "winogrande": 1267,
             "openbookqa": 500, "sciq": 1000, "lambada_openai": 5153}
PINS = {"allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
        "Rowan/hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "baber/piqa": "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
        "allenai/winogrande": "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
        "allenai/openbookqa": "388097ea7776314e93a529163e0fea805b8a6454",
        "allenai/sciq": "2c94ad3e1aafab77146f384e23536f97a4849815",
        "EleutherAI/lambada_openai": "900124bf3b8235c6daf21033af9948b3f07346c4"}
SETTINGS = {"num_fewshot": 0, "batch_size": 32, "max_length": 8192, "add_bos_token": False, "dtype": "bfloat16",
            "attn_implementation": "sdpa", "softmax_dtype": "float32", "bootstrap_iters": 0, "log_samples": True}
SEED, CHUNKS, CHUNK = 20261111, 10, 1000
ARMS = ("nv-full", "quartet2", "mosaic", "nv-mixed")


def check_lm_eval(site=None, *, strict_version=True):
    import lm_eval
    path = Path(lm_eval.__file__).resolve()
    if strict_version and lm_eval.__version__ != LM_EVAL:
        raise RuntimeError(f"lm_eval {lm_eval.__version__} installed; paper pinned {LM_EVAL} (pass --allow-any-lm-eval to override)")
    if site is not None and not path.is_relative_to(Path(site).resolve()):
        raise RuntimeError(f"lm_eval imported from {path}, outside --lm-eval-site {site}")
    return {"version": lm_eval.__version__, "file": str(path)}


def load_tasks(manager, *, verify_pins=True):
    tasks = manager.load(list(TASKS))["tasks"]
    record = {}
    for name in TASKS:
        task = tasks[name]
        files = sorted({f["filename"] for split in task.dataset.values() for f in split.cache_files})
        pin = PINS[task.DATASET_PATH]
        if len(task.eval_docs) != DOCUMENTS[name]:
            raise ValueError(f"{name}: {len(task.eval_docs)} documents; expected {DOCUMENTS[name]}")
        if verify_pins and (not files or not all(f"/{pin}/" in f for f in files)):
            raise ValueError(f"{name}: cached dataset {files[:1]} differs from pinned commit {pin}")
        record[name] = {"documents": len(task.eval_docs), "dataset": task.DATASET_PATH, "commit": pin}
    return tasks, record


def warm(args):
    check_lm_eval(args.lm_eval_site, strict_version=not args.allow_any_lm_eval)
    from lm_eval.tasks import TaskManager
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    _, record = load_tasks(TaskManager(), verify_pins=not args.allow_any_lm_eval)
    with TemporaryDirectory() as scratch:
        shutil.copytree(home, Path(scratch) / "hf", symlinks=True)
        environment = {**os.environ, "HF_HOME": str(Path(scratch) / "hf"), "HF_HUB_OFFLINE": "1",
                       "HF_DATASETS_OFFLINE": "1"}
        cmd = [sys.executable, "-m", "morse_nvfp4.downstream", "tasks"]
        if args.lm_eval_site is not None:
            cmd += ["--lm-eval-site", str(args.lm_eval_site)]
        if args.allow_any_lm_eval:
            cmd += ["--allow-any-lm-eval"]
        out = subprocess.run(cmd, env=environment, check=True, stdout=subprocess.PIPE, text=True).stdout
    if json.loads(out.splitlines()[-1]) != record:
        raise RuntimeError("offline reload differs from the warmed tasks")
    atomic_json(args.output / "warm.json", {"tasks": record, "offline_reload": "identical",
        "hub_snapshots": sorted(str(p.relative_to(home)) for p in home.glob("hub/datasets--*/snapshots/*"))})


def load_model(source, spec):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    model, info = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                       output_loading_info=True)
    if any(info.values()):
        raise RuntimeError(f"HF loading info is not empty: {info}")
    saved = load_file(source / "model.safetensors")
    for key in [key for key, value in saved.items() if key.endswith(GDN_GAIN)]:
        if saved[key].dtype != torch.float32:
            raise RuntimeError(f"exported GDN gain is not FP32: {key}")
        model.get_parameter(key).data = saved[key].clone()
    state = model.state_dict()
    if (not set(saved) <= set(state) <= set(saved) | {"lm_head.weight"}
            or any(not torch.equal(state[key].to(value.dtype), value) for key, value in saved.items())):
        raise RuntimeError("HF state differs from the exported safetensors")
    head, embedding = model.get_output_embeddings().weight, model.get_input_embeddings().weight
    if spec.tie_embeddings != (head.data_ptr() == embedding.data_ptr()):
        raise RuntimeError("HF output head tying differs from the model contract")
    layer = getattr(model.model.layers[0], "linear_attn", None)

    def name(f):
        return None if f is None else f"{getattr(f, '__module__', None)}.{getattr(f, '__qualname__', None)}"

    record = {"tensors": len(saved), "tied": spec.tie_embeddings,
              "dtype_differences": sorted(key for key, value in saved.items() if state[key].dtype != value.dtype),
              "gdn": None if layer is None else {"norm": name(type(layer.norm)),
                                                 "causal_conv1d_fn": name(layer.causal_conv1d_fn),
                                                 "chunk_gated_delta_rule": name(layer.chunk_gated_delta_rule)}}
    return model.cuda().eval(), record


def heldout_ce(model, source, export):
    import torch
    import torch.nn.functional as functional
    from .heldout import load
    panels = load(export["heldout_panels"], export["model"], export["heldout_panels_sha256"])
    start, count = panels["panels"]["final"]["start_window"], panels["panels"]["final"]["sequences"]
    width = 4 * (panels["sequence_length"] + 1)
    native = json.loads((source / "native-heldout-final.json").read_text())
    rows = sorted(native["windows"], key=lambda row: row["sequence_id"])
    if (sys.byteorder != "little" or [row["sequence_id"] for row in rows] != list(range(count))
            or statistics.mean(row["ce"] for row in rows) != native["mean_ce"]):
        raise ValueError("native held-out windows differ from the panel")
    with open(panels["path"], "rb") as stream:
        stream.seek(start * width)
        raw = stream.read(count * width)
    device, values = next(model.parameters()).device, []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            block = raw[i * width:(i + 1) * width]
            if not hashlib.sha256(block).hexdigest() == row["content_sha256"] == panels["window_sha256"][start + i]:
                raise ValueError(f"held-out window {i} differs from the panel manifest")
            window = torch.frombuffer(bytearray(block), dtype=torch.int32).to(device=device, dtype=torch.long)
            logits = model(input_ids=window[None, :-1]).logits[0]
            values.append(float(functional.cross_entropy(logits.float(), window[1:], reduction="none").double().mean()))
    deltas = [value - row["ce"] for value, row in zip(values, rows)]
    return {"windows": count, "hf_mean_ce": statistics.mean(values), "native_mean_ce": native["mean_ce"],
            "mean_difference": statistics.mean(deltas), "difference_se": statistics.stdev(deltas) / math.sqrt(count),
            "max_abs_difference": max(map(abs, deltas))}, values


def guard(lm):
    counts, original, bos = {"requests": 0, "bos": 0, "truncated": 0}, lm._loglikelihood_tokens, lm.tokenizer.bos_token_id

    def checked(requests, **kwargs):
        for _, context, continuation in requests:
            counts["requests"] += 1
            counts["bos"] += bos is not None and bos in context + continuation
            counts["truncated"] += len(context) + len(continuation) > lm.max_length + 1
        if counts["bos"] or counts["truncated"]:
            raise RuntimeError(f"requests with BOS or truncation: {counts}")
        return original(requests, **kwargs)
    lm._loglikelihood_tokens = checked
    return counts


def evaluate(source, target, manager, site=None, *, strict_version=True):
    import gc
    import torch
    import datasets
    import transformers
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.utils import handle_non_serializable
    from .models import get_spec
    export = json.loads((source / "export.json").read_text())
    spec, times, clock = get_spec(export["model"]), {}, time.perf_counter()
    partial = target.with_name(f"{target.name}.partial-{uuid.uuid4().hex}")
    partial.mkdir(parents=True)
    model, checks = load_model(source, spec)
    times["load"], clock = time.perf_counter() - clock, time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    ce, windows = heldout_ce(model, source, export)
    atomic_json(partial / "heldout-ce.json", {**ce, "hf_ce": windows})
    if abs(ce["mean_difference"]) >= .01:
        raise RuntimeError(f"HF held-out CE differs from the native run by {ce['mean_difference']}: export or mapping")
    times["heldout_ce"], clock = time.perf_counter() - clock, time.perf_counter()
    lm = HFLM(pretrained=model, backend="causal", tokenizer=str(source), batch_size=SETTINGS["batch_size"],
              max_length=SETTINGS["max_length"], add_bos_token=False, prefix_token_id=spec.eos_token_id,
              softmax_dtype=SETTINGS["softmax_dtype"])
    counts = guard(lm)
    tasks, record = load_tasks(manager, verify_pins=strict_version)
    result = simple_evaluate(model=lm, tasks=[tasks[name] for name in TASKS], num_fewshot=0, log_samples=True,
                             bootstrap_iters=0, task_manager=manager)
    times["lm_eval"], clock = time.perf_counter() - clock, time.perf_counter()
    samples, items = result.pop("samples"), {}
    for name in TASKS:
        rows = sorted(samples[name], key=lambda row: row["doc_id"])
        if [row["doc_id"] for row in rows] != list(range(DOCUMENTS[name])):
            raise RuntimeError(f"{name} samples do not cover each document once")
        with (partial / f"samples_{name}.jsonl").open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row, default=handle_non_serializable, ensure_ascii=False) + "\n")
        items[name] = {"doc_id": [row["doc_id"] for row in rows], "doc_hash": [row["doc_hash"] for row in rows],
                       **{out: [row[key] for row in rows] for key, out in
                          (("acc", "acc"), ("acc_norm", "acc_norm"), ("perplexity", "loglik")) if key in rows[0]}}
    atomic_json(partial / "items.json", items)
    (partial / "results.json").write_text(json.dumps(result, default=handle_non_serializable, indent=2) + "\n")
    atomic_json(partial / "complete.json", {
        "label": target.name, "model": spec.name, "export_sha256": sha256(source / "export.json"),
        "lm_eval": check_lm_eval(site, strict_version=strict_version),
        "settings": {**SETTINGS, "prefix_token_id": spec.eos_token_id},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "datasets": datasets.__version__,
                     **{name: _version(name) for name in ("flash-linear-attention", "causal-conv1d")}},
        "state": checks, "heldout_ce": ce, "requests": counts, "tasks": record,
        "metrics": {name: result["results"][name][f"{metric},none"] for name, metric in TASKS.items()},
        "seconds": {**times, "write": time.perf_counter() - clock},
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
    partial.rename(target)
    del lm, model
    gc.collect()
    torch.cuda.empty_cache()


def _version(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def run(args):
    strict = not args.allow_any_lm_eval
    check_lm_eval(args.lm_eval_site, strict_version=strict)
    if args.offline and (os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("HF_DATASETS_OFFLINE") != "1"):
        raise RuntimeError("--offline requires HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1")
    from lm_eval.tasks import TaskManager
    manager = TaskManager()
    for label in args.labels:
        done = (args.output / label / "complete.json").exists()
        if not done:
            evaluate(args.exports / label, args.output / label, manager, args.lm_eval_site, strict_version=strict)
        print(json.dumps({"event": "already_evaluated" if done else "evaluated", "label": label}), flush=True)


def matrices(items):
    import numpy as np
    names = sorted(items)
    first, out = items[names[0]], {}
    for task, metric in TASKS.items():
        for name in names:
            if (items[name][task]["doc_id"], items[name][task]["doc_hash"]) != (first[task]["doc_id"], first[task]["doc_hash"]):
                raise ValueError(f"{name} and {names[0]} score different {task} items")
        out[task] = np.array([items[name][task][metric] for name in names], dtype=float).T
        if not np.isin(out[task], (0., 1.)).all():
            raise ValueError(f"{task} {metric} is not 0/1")
    return names, out


def resample(x, rng):
    import numpy as np
    n = len(x)
    return np.concatenate([rng.multinomial(n, np.full(n, 1 / n), size=CHUNK) @ x / n for _ in range(CHUNKS)])


def describe(point, draws):
    import numpy as np
    low, high = np.percentile(draws, [2.5, 97.5])
    se = float(draws.std(ddof=1))
    return {"delta": float(point), "ci95": [float(low), float(high)], "bootstrap_se": se, "mde80": 2.80 * se}


def mcnemar(a, b):
    n, only_a, only_b = len(a), int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return {"n": n, "a_only": only_a, "b_only": only_b, "discordance": (only_a + only_b) / n,
            "mcnemar_se": math.sqrt(only_a + only_b - (only_a - only_b) ** 2 / n) / n}


def contrast(pairs, x, m):
    import numpy as np
    out, point, draws = {}, 0., 0.
    for task in TASKS:
        task_point = float(np.mean([x[task][:, a].mean() - x[task][:, b].mean() for a, b in pairs]))
        task_draws = np.mean([m[task][:, a] - m[task][:, b] for a, b in pairs], axis=0)
        out[task] = {**describe(task_point, task_draws),
                     **(mcnemar(x[task][:, pairs[0][0]], x[task][:, pairs[0][1]]) if len(pairs) == 1 else {})}
        point, draws = point + task_point / len(TASKS), draws + task_draws / len(TASKS)
    out["average"] = describe(point, draws)
    if len(pairs) == 1:
        out["average"]["mcnemar_se"] = math.sqrt(sum(out[task]["mcnemar_se"] ** 2 for task in TASKS)) / len(TASKS)
    return out


def contrasts(names, extra=()):
    present = set(names)
    blocks = sorted({name.split("-", 1)[0] for name in names})
    out = {f"{name} - {name.split('-', 1)[0]}-bf16": [(name, name.split("-", 1)[0] + "-bf16")] for name in names
           if not name.endswith("-bf16") and name.split("-", 1)[0] + "-bf16" in present}
    out.update({f"{b}-morse-4d - {b}-{arm}": [(f"{b}-morse-4d", f"{b}-{arm}")] for b in blocks for arm in ARMS
                if {f"{b}-morse-4d", f"{b}-{arm}"} <= present})
    pooled = [(f"{b}-morse-4d", f"{b}-nv-mixed") for b in blocks if {f"{b}-morse-4d", f"{b}-nv-mixed"} <= present]
    if pooled:
        out["pooled morse-4d - nv-mixed"] = pooled
    out.update({f"{a} - {b}": [(a, b)] for a, b in extra})
    return out


def summarize(labels, extra=()):
    import numpy as np
    if any("-" not in name for name in labels):
        raise ValueError("labels must be <block>-<arm>")
    names, x = matrices({name: value["items"] for name, value in labels.items()})
    rng = np.random.default_rng(SEED)
    m = {task: resample(x[task], rng) for task in TASKS}
    column = {name: i for i, name in enumerate(names)}
    accuracy = {name: {task: float(x[task][:, i].mean()) for task in TASKS} for i, name in enumerate(names)}
    for row in accuracy.values():
        row["average"] = sum(row[task] for task in TASKS) / len(TASKS)
    first = labels[names[0]]["items"]
    return {"schema": "downstream-summary-v1", "labels": names, "tasks": TASKS, "seed": SEED,
            "resamples": CHUNKS * CHUNK, "documents": {task: len(x[task]) for task in TASKS},
            "doc_hash_sha256": {task: hashlib.sha256("\n".join(first[task]["doc_hash"]).encode()).hexdigest()
                                for task in TASKS},
            "accuracy": accuracy,
            "lambada_perplexity": {name: math.exp(-statistics.fmean(labels[name]["items"]["lambada_openai"]["loglik"]))
                                   for name in names if "loglik" in labels[name]["items"]["lambada_openai"]},
            "heldout_ce": {name: labels[name]["complete"].get("heldout_ce") for name in names},
            "contrasts": {key: {"pairs": pairs, **contrast([(column[a], column[b]) for a, b in pairs], x, m)}
                          for key, pairs in contrasts(names, extra).items()},
            "method": ("paired item bootstrap: per task 10 x 1000 multinomial item resamples shared by every label; "
                       "average = unweighted mean of the 8 task means (stratified); percentile 95% CI; "
                       "MDE80 = 2.80 x bootstrap SE")}


def stats(args):
    labels = {}
    for root in args.results:
        for path in sorted(Path(root).glob("*/complete.json")):
            if ".partial-" in path.parent.name:
                continue
            if path.parent.name in labels:
                raise ValueError(f"label {path.parent.name} appears twice")
            labels[path.parent.name] = {"complete": json.loads(path.read_text()),
                                        "items": json.loads((path.parent / "items.json").read_text())}
    if set(labels) != set(args.labels):
        raise ValueError(f"results differ from expected labels: missing {sorted(set(args.labels) - set(labels))}, "
                         f"extra {sorted(set(labels) - set(args.labels))}")
    atomic_json(args.output, summarize(labels, [tuple(pair.split(",")) for pair in args.contrast]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("warm", "tasks", "run"):
        command = commands.add_parser(name)
        command.add_argument("--lm-eval-site", type=Path, default=None,
                             help="optional directory that lm_eval must be imported from")
        command.add_argument("--allow-any-lm-eval", action="store_true",
                             help="skip strict lm-eval 0.4.13 and dataset commit pin checks")
    commands.choices["warm"].add_argument("--output", type=Path, required=True)
    commands.choices["run"].add_argument("--exports", type=Path, required=True)
    commands.choices["run"].add_argument("--labels", nargs="+", required=True)
    commands.choices["run"].add_argument("--output", type=Path, required=True)
    commands.choices["run"].add_argument("--offline", action="store_true",
                                         help="require HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1")
    summary = commands.add_parser("stats")
    summary.add_argument("--results", type=Path, nargs="+", required=True)
    summary.add_argument("--labels", nargs="+", required=True)
    summary.add_argument("--output", type=Path, required=True)
    summary.add_argument("--contrast", action="append", default=[], help="extra label pair a,b (a - b)")
    args = parser.parse_args(argv)
    if args.command == "tasks":
        check_lm_eval(args.lm_eval_site, strict_version=not args.allow_any_lm_eval)
        from lm_eval.tasks import TaskManager
        print(json.dumps(load_tasks(TaskManager(), verify_pins=not args.allow_any_lm_eval)[1]), flush=True)
    else:
        {"warm": warm, "run": run, "stats": stats}[args.command](args)


if __name__ == "__main__":
    main()
