"""Export Megatron DCP checkpoints as Hugging Face BF16 model directories (with Qwen3.5 GDN norm gains in FP32)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import uuid

from .evidence import atomic_json, canonical
from .heldout import _tokenizer_fingerprint, load as load_panels
from .models import data_spec, get_spec, hf_config, map_native_to_hf
from .prepare_data import sha256

SCHEMA = "hf-export-v1"
MODEL = ("embedding.", "decoder.", "output_layer.")
MASTER = "optimizer.state.fp32_param."
SPLITS = {"self_attention.in_proj.weight": ("query", "key", "value", "z", "beta", "alpha"),
          "self_attention.conv1d.weight": ("query", "key", "value")}
ARCH = {("qwen", True): "Qwen3_5ForCausalLM", ("llama", False): "LlamaForCausalLM",
        ("gemma", False): "Gemma3ForCausalLM"}
GDN_GAIN = ".linear_attn.norm.weight"


def read(checkpoint, keep):
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata
    reader = dcp.FileSystemReader(str(checkpoint))
    state = {key: torch.empty(tuple(item.size), dtype=item.properties.dtype)
             for key, item in reader.read_metadata().state_dict_metadata.items()
             if isinstance(item, TensorStorageMetadata) and keep(key)}
    if state:
        dcp.load(state, storage_reader=reader, no_dist=True,
                 planner=DefaultLoadPlanner(flatten_state_dict=False, allow_partial_load=True))
    return state


def native_names(stored, spec):
    """Unstack layer tensors and recombine split GDN projections into Megatron Core names."""
    import torch
    flat, parts, native = {}, {}, {}
    for key, tensor in stored.items():
        rest = key.removeprefix("decoder.layers.")
        if rest != key and not rest.split(".", 1)[0].isdigit():
            if tensor.shape[0] != spec.num_layers:
                raise ValueError(f"stacked {key} does not hold {spec.num_layers} layers")
            flat.update({f"decoder.layers.{i}.{rest}": tensor[i] for i in range(spec.num_layers)})
        else:
            flat[key] = tensor
    for key, tensor in flat.items():
        base, _, part = key.rpartition(".")
        names = next((names for suffix, names in SPLITS.items() if base.endswith("." + suffix)), ())
        if part in names:
            parts.setdefault(base, {})[part] = tensor
        else:
            native[key] = tensor
    for base, sections in parts.items():
        names = next(names for suffix, names in SPLITS.items() if base.endswith("." + suffix))
        if set(sections) != set(names):
            raise ValueError(f"split {base} has sections {sorted(sections)}")
        native[base] = torch.cat([sections[name] for name in names])
    expected = spec.parameter_shapes()
    wrong = sorted(set(native) ^ set(expected)) + sorted(
        key for key in set(native) & set(expected) if tuple(native[key].shape) != expected[key])
    if wrong:
        raise ValueError(f"checkpoint inventory differs from {spec.name}: {wrong[:8]}")
    return native


def copy_tokenizer(source, record, destination):
    files = sorted(path for path in Path(source).iterdir() if path.is_file())
    rows = [{"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)} for path in files]
    if rows != record["files"] or _tokenizer_fingerprint(source) != record["sha256"]:
        raise ValueError("tokenizer files differ from the dataset manifest")
    for path, row in zip(files, rows):
        shutil.copyfile(path, destination / path.name)
        if sha256(destination / path.name) != row["sha256"]:
            raise ValueError(f"tokenizer copy differs: {path.name}")
    return {"source": str(source), "sha256": record["sha256"], "files": rows}


def convert(checkpoint, spec):
    import torch
    stored = read(checkpoint, lambda key: key.startswith(MODEL))
    if any(t.dtype != torch.bfloat16 or not bool(torch.isfinite(t).all()) for t in stored.values()):
        raise ValueError("checkpoint model tensors must be finite BF16")
    masters = read(checkpoint, lambda key: key.startswith(MASTER) and key[len(MASTER):] in stored)
    unequal = sorted(key for key in stored if MASTER + key in masters
                     and not torch.equal(masters[MASTER + key].to(torch.bfloat16), stored[key]))
    receipt = {"dcp_model_keys": sorted(stored),
               "masters": {"present": len(masters), "absent": len(stored) - len(masters),
                           "bf16_equal": len(masters) - len(unequal), "unequal": unequal}}
    del masters
    native = native_names(stored, spec)
    mapped = map_native_to_hf(native.items(), spec)
    tensors = {key: value.clone(memory_format=torch.contiguous_format) for key, value in mapped.items()
               if not (spec.tie_embeddings and key == "lm_head.weight")}
    gains = sorted(key for key in tensors if key.endswith(GDN_GAIN))
    for key in gains:
        layer = key.split(".")[2]
        tensors[key] = native[f"decoder.layers.{layer}.self_attention.out_norm.weight"].float() + 1
    receipt["fp32_gdn_gains"] = len(gains)
    return tensors, receipt


def write_config(spec, directory):
    config = hf_config(spec)
    config.architectures = [ARCH[spec.family, spec.hybrid]]
    config.save_pretrained(directory)


def export(entry, output):
    import torch
    import safetensors
    from safetensors.torch import save_file
    import transformers
    label, stage, step = entry["label"], Path(entry["stage"]), int(entry["step"])
    if "/" in label or "-" not in label:
        raise ValueError(f"label must be <block>-<arm>: {label!r}")
    target = Path(output) / label
    if target.exists():
        return None
    complete = json.loads((stage / "complete.json").read_text())
    config = complete["config"]
    spec = get_spec(config["model"])
    if (spec.family, spec.hybrid) not in ARCH:
        raise ValueError(f"no HF export for {spec.name}")
    manifest_path = Path(config["dataset_manifest"])
    if sha256(manifest_path) != config["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest differs from the stage's")
    manifest = json.loads(manifest_path.read_text())
    panels = load_panels(entry["heldout_panels"], spec.name)
    final = panels["panels"]["final"]
    native = json.loads(Path(entry["native_heldout"]).read_text())
    windows = sorted(native["windows"], key=lambda row: row["sequence_id"])
    if (manifest["model"] != data_spec(spec.name).name or panels["tokenizer_sha256"] != manifest["tokenizer"]["sha256"]
            or native["panel"] != "final" or native["panel_manifest_sha256"] != panels["manifest_sha256"]
            or [row["sequence_id"] for row in windows] != list(range(final["sequences"]))
            or any(row["content_sha256"] != panels["window_sha256"][final["start_window"] + row["sequence_id"]]
                   for row in windows)):
        raise ValueError("dataset, held-out panel and native held-out windows disagree")
    checkpoint = stage / "checkpoints" / f"iter_{step:07d}"
    tensors, receipt = convert(checkpoint, spec)
    partial = target.with_name(f"{label}.partial-{uuid.uuid4().hex}")
    partial.mkdir(parents=True)
    save_file(tensors, partial / "model.safetensors", metadata={"format": "pt"})
    write_config(spec, partial)
    tokenizer = copy_tokenizer(manifest_path.parent / "tokenizer", manifest["tokenizer"], partial)
    shutil.copyfile(entry["native_heldout"], partial / "native-heldout-final.json")
    receipt.update({
        "schema": SCHEMA, "label": label, "model": spec.name, "architecture": ARCH[spec.family, spec.hybrid],
        "stage": str(stage), "step": step, "stage_passed": complete.get("passed"), "checkpoint": str(checkpoint),
        "metadata_sha256": sha256(checkpoint / ".metadata"),
        "distcp_bytes": {path.name: path.stat().st_size for path in sorted(checkpoint.glob("*.distcp"))},
        "dataset_manifest": str(manifest_path), "dataset_manifest_sha256": config["dataset_manifest_sha256"],
        "heldout_panels": panels["manifest_path"], "heldout_panels_sha256": panels["manifest_sha256"],
        "native_heldout": entry["native_heldout"], "native_heldout_sha256": sha256(entry["native_heldout"]),
        "native_mean_ce": native["mean_ce"], "tokenizer": tokenizer,
        "safetensors_keys": len(tensors), "safetensors_sha256": sha256(partial / "model.safetensors"),
        "tensors": canonical(tensors), "tied_lm_head_dropped": spec.tie_embeddings,
        "versions": {"torch": torch.__version__, "safetensors": safetensors.__version__,
                     "transformers": transformers.__version__}})
    atomic_json(partial / "export.json", receipt)
    partial.rename(target)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True,
                        help="JSON list of {label, stage, step, native_heldout, heldout_panels}")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    entries = json.loads(args.list.read_text())
    if len({entry["label"] for entry in entries}) != len(entries):
        raise ValueError("labels repeat")
    for entry in entries:
        receipt = export(entry, args.output)
        print(json.dumps({"event": "exported" if receipt else "already_exported", "label": entry["label"],
                          **({key: receipt[key] for key in ("safetensors_keys", "masters", "native_mean_ce")}
                             if receipt else {})}), flush=True)


if __name__ == "__main__":
    main()
