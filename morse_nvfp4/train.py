"""Portable single-node torchrun launcher for Morse NVFP4 pretraining and benchmarks.

Resolves a JSON config template with dataset manifest, held-out panels, optional resume/branch paths,
and GPU count, writes the resolved config into ``--run-dir``, and launches ``torchrun -m morse_nvfp4.runtime``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .evidence import atomic_json
from .prepare_data import sha256
from .runtime import validate_config

DEFAULT_ENV = {
    "OMP_NUM_THREADS": "1",
    "PYTHONUNBUFFERED": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "CUDA_DEVICE_MAX_CONNECTIONS": "32",
    "NVTE_FLASH_ATTN": "0",
    "NVTE_FUSED_ATTN": "1",
    "NVTE_UNFUSED_ATTN": "0",
    "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "1",
    "NVTE_NVFP4_DISABLE_RHT": "0",
    "NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING": "0",
    "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": "0",
    "NVTE_USE_FAST_MATH": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def resolve_config(base_config: dict, *, dataset_manifest: Path | None = None,
                   heldout_panels: Path | None = None, gpus: int | None = None,
                   max_updates: int | None = None, decay_branch_stage: Path | None = None,
                   warmup_branch_stage: Path | None = None, branch_step: int | None = None) -> dict:
    config = dict(base_config)
    if gpus is not None:
        config["data_parallel_size"] = gpus
    if dataset_manifest is not None:
        path = Path(dataset_manifest).resolve()
        config["dataset_manifest"] = str(path)
        config["dataset_manifest_sha256"] = sha256(path)
    if heldout_panels is not None:
        path = Path(heldout_panels).resolve()
        config["heldout_panels"] = str(path)
        config["heldout_panels_sha256"] = sha256(path)
    if max_updates is not None:
        config["max_updates"] = max_updates
    if decay_branch_stage is not None:
        if branch_step is None:
            raise ValueError("--decay-branch-from requires --branch-step")
        config["decay_branch"] = {"stage": str(Path(decay_branch_stage).resolve()), "step": branch_step}
    if warmup_branch_stage is not None:
        if branch_step is None:
            raise ValueError("--warmup-branch-from requires --branch-step")
        config["warmup_branch"] = {"stage": str(Path(warmup_branch_stage).resolve()), "step": branch_step}
    validate_config(config)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="JSON config file from configs/")
    parser.add_argument("--run-dir", type=Path, required=True, help="output directory for logs and checkpoints")
    parser.add_argument("--phase", choices=("train", "benchmark"), default="train")
    parser.add_argument("--gpus", type=int, default=None, help="number of local GPUs (overrides data_parallel_size)")
    parser.add_argument("--dataset-manifest", type=Path, default=None, help="path to tokenized dataset manifest.json")
    parser.add_argument("--heldout-panels", type=Path, default=None, help="path to held-out panels manifest.json")
    parser.add_argument("--resume-from", type=Path, default=None, help="previous run directory to resume from")
    parser.add_argument("--decay-branch-from", type=Path, default=None,
                        help="parent 100-tpp WSD run directory for a shorter WSD decay branch")
    parser.add_argument("--warmup-branch-from", type=Path, default=None,
                        help="parent BF16/MXFP8 warm-up run directory to branch into NVFP4")
    parser.add_argument("--branch-step", type=int, default=None, help="checkpoint step for decay/warm-up branch")
    parser.add_argument("--max-updates", type=int, default=None, help="stop early after this many updates")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--dry-run", action="store_true", help="validate config and print torchrun command without running")
    args = parser.parse_args(argv)

    base = json.loads(args.config.read_text())
    config = resolve_config(
        base, dataset_manifest=args.dataset_manifest, heldout_panels=args.heldout_panels,
        gpus=args.gpus, max_updates=args.max_updates,
        decay_branch_stage=args.decay_branch_from, warmup_branch_stage=args.warmup_branch_from,
        branch_step=args.branch_step,
    )
    run_dir = args.run_dir.resolve()
    resume_from = args.resume_from or args.decay_branch_from or args.warmup_branch_from
    nproc = config.get("data_parallel_size", 4)
    resolved_path = run_dir / "launch-config.json"
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc-per-node={nproc}",
        f"--master-port={args.master_port}",
        "-m", "morse_nvfp4.runtime",
        "--config", str(resolved_path),
        "--run-dir", str(run_dir),
        "--phase", args.phase,
    ]
    if resume_from is not None:
        cmd += ["--resume-from", str(Path(resume_from).resolve())]

    if args.dry_run:
        print(json.dumps({"command": cmd, "config": config}, indent=2, sort_keys=True))
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(resolved_path, config)
    env = {**DEFAULT_ENV, **os.environ}
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
