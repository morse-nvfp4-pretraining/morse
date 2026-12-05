# Morse: Full NVFP4 Pretraining with Near-Optimal Unbiased Gradients

Official code release for **Morse: Full NVFP4 Pretraining with Near-Optimal Unbiased Gradients** ([Project Page & Technical Report](https://morse-nvfp4-pretraining.github.io/)).

**Morse** (**M**ean-corrected, **O**rthogonally **R**otated, **S**cale-shifted **E**ncoding) is an unbiased NVFP4 encoder for 4-bit LLM pretraining on NVIDIA Blackwell GPUs. It separates bias removal from error reduction via:

1. **Dense random orthogonal rotation** — block-diagonal Haar($64$)$\times 2$ orthogonal matrices (applied to each 128-wide contraction block, shared between both GEMM operands so $R^\top R = I$ cancels in the product).
2. **Random power-of-two tensor-scale shift** — a single scalar shift $2^U$ with $U \sim \mathrm{Uniform}[0, 1)$ per tensor, making the expected shrink constant invariant to input magnitude.
3. **Deterministic best-of-four microscale search (`Morse-4d`)** — for each 16-element group, select the lowest-MSE E4M3 microscale among four offsets `(-1, 0, +4, +5)` steps around $\mathrm{round}_{\mathrm{E4M3}}(\mathrm{amax} / 6)$.
4. **One offline correction constant** — divide the tensor scale by $c = \mathbb{E}\langle y, Q(y)\rangle / \mathbb{E}\|y\|^2$ (`c = 0.99111484` for `Morse-4d`, `c = 0.99663457` for `Morse-2d`), eliminating gradient shrink bias without per-group stochastic rounding.

In the forward pass, `Morse-4d` uses the same deterministic best-of-four microscale search with $R = I$, $u = 0$, $c = 1$, saving only compact 4-bit payloads; in the backward pass, fused Blackwell (`sm_100a` / `tcgen05`) CUDA kernels re-encode both operands under the shared rotation and feed directly into stock NVIDIA Transformer Engine NVFP4 GEMMs.

### Headline Results

- **100% NVFP4 linear layers**: trains Qwen3.5-0.8B, Llama-3.2-1B, and Gemma-3-1B across both Muon and AdamW with **zero BF16 fallback layers**, no BF16/MXFP8 warm-up, and no new hyperparameters.
- **Near-optimal unbiased error**: sits within **4%** of the lowest achievable NVFP4 rounding error (**3.2%** above the theoretical unbiased NVFP4 GEMM error floor).
- **Quality**: cuts the held-out BF16 loss gap by **47–53%** over NVIDIA full NVFP4 at 20 tokens/parameter with Muon (**46–53%** including AdamW), and by **36–45%** over NVIDIA mixed NVFP4 (which keeps the final ~15% of layers in BF16) across 25, 50, and 100 tokens/parameter (up to 75B tokens).
- **Speed**: runs the forward + backward linear layers of a Llama-3.1 405B decoder block **3.14× faster** than BF16 and **1.32× faster** than NVIDIA mixed NVFP4 on a single B200 GPU (**2.51×** vs. **1.64×** at equal held-out loss at 50 tpp).

---

## Repository Layout

```text
morse_nvfp4/
├── nn.py                     # 1-line drop-in MorseLinear, patch_linear (CPU/any-GPU), patch_transformer_engine (B200)
├── bench.py                  # `morse-bench` CLI: 5-shape + real-gradient NVFP4 quantizer stress test
├── bench_b200.py             # `morse-b200-quickstart` CLI: 2-min Blackwell verification & speed check
├── morse.py                  # Core Morse-1d/2d/4d algorithm (PyTorch reference + CUDA dispatch)
├── morse_cuda.py             # Fused Blackwell single-matrix Morse encoder loader
├── morse_grouped_cuda.py     # Fused Blackwell tcgen05 production Morse encoder loader
├── csrc/
│   ├── morse/                # Standalone Blackwell tcgen05 Morse kernels
│   ├── morse_grouped/        # Production Blackwell tcgen05 Morse kernels (used in training)
│   ├── quartet2/             # Quartet II (Four Over Six + MS-EDEN) baseline kernels (Apache-2.0)
│   ├── quartet2_backward/    # Mosaic gradient-only MS-EDEN kernel (Apache-2.0)
│   └── scale_search_lab/     # Standalone CUDA microscale-search & least-squares kernel benchmark
├── ablation.py               # Transformer Engine NVFP4 encoder adapter (Morse / Quartet II / Mosaic / QUASAR)
├── ablation_protocol.py      # Explicit selector validation and checkpoint sidecar protocol
├── quartet2.py               # Base Transformer Engine NVFP4 quantizer & GEMM integration
├── quartet2_native.py        # Quartet II CUDA extension loader & FP32 decode helper
├── quartet2_backward.py      # Mosaic gradient-only MS-EDEN CUDA loader & PyTorch reference
├── quasar.py                 # QUASAR 1x16 activation-weighted weight quantizer (Triton + eager)
├── quartet2_quasar.py        # QUASAR-fitted Quartet II weight encoder
├── ms_eden.py                # Stock-TE forward + Morse/MS-EDEN backward adapter
├── models.py                 # Qwen3.5-0.8B, Llama-3.2-1B, Gemma-3-1B specs & HF weight mapping
├── gemma.py                  # Gemma-3-1B Megatron-Bridge fixes & TE fused GeGLU
├── optimizer.py              # Native Muon (with batched Newton-Schulz) & AdamW configuration
├── precision.py              # BF16 verification graph and precision proof
├── runtime.py                # Megatron-Bridge training, resume, branching & diagnostics runtime
├── train.py                  # Portable torchrun training CLI
├── prepare_data.py           # DCLM-baseline-1.0 parquet fetcher & deterministic token sharding
├── token_loader.py           # Deterministic streaming token window loader with exact cursor resume
├── data.py                   # Megatron-Bridge dataset provider wrapper
├── heldout.py                # Fixed held-out BF16/NVFP4 evaluation panel builder & loader
├── evaluate_checkpoint.py    # Checkpoint held-out cross-entropy evaluator
├── export_hf.py              # Megatron DCP -> HuggingFace safetensors exporter
├── downstream.py             # Zero-shot lm-eval harness runner & paired bootstrap/McNemar statistics
├── diagnostics.py            # Gradient bias/variance moments & operand/weight monitors
├── diagnose_checkpoint.py    # Checkpoint gradient-bias diagnostic CLI
├── throughput_*.py           # Exact Qwen3.5 throughput helpers (CE overwrite, conv mix, GDN split)
└── experiments/
    ├── common.py             # Shared operand capture, manifest verification, rotation utilities
    ├── morse_check.py        # Calibration, scale-shift flatness, bias battery, real GEMM error
    ├── morse_ablation_check.py # Static component ablations (rotation, shift, 1d vs 4d, MS-EDEN, NVIDIA)
    ├── morse_bridge.py       # Bridge from MS-EDEN to Morse-4d, n-scale sweep, least-squares, rotation search
    ├── rotation_shared.py    # Shared-row best-of-K rotation search & K=8 bias battery
    ├── nonconvex_group.py    # Non-convex piecewise-quadratic microscale envelope analysis/plot
    ├── scale_search_lab.py   # nvcc/ptxas/SASS analysis and timing of scale-search thread layouts
    └── layer_speed.py        # Dense Llama-3.1 8B/70B/405B linear-layer forward+backward speed benchmark

configs/
├── qwen3_5_0.8b/
│   ├── muon/                 # 13 controlled 20-tpp arms (7,176 updates)
│   ├── adamw/                # 13 controlled 20-tpp arms (7,176 updates)
│   ├── long_horizon/         # WSD 100-tpp (35,877), 50-tpp (17,939), 25-tpp (8,970) runs
│   └── warmup/               # 100-update BF16 & MXFP8 warm-up prefixes
├── llama3_2_1b/muon/         # 13 controlled 20-tpp arms (11,786 updates)
└── gemma3_1b/muon/           # 13 controlled 20-tpp arms (9,536 updates)

notebooks/
└── derive_morse_from_scratch.ipynb  # Self-contained pure-PyTorch derivation & verification

tests/                        # CPU unit test suite covering math, configs, data, eval, and experiments
```

---

## Requirements & Installation

- **Pure-PyTorch reference & unit tests**: Python 3.11+, PyTorch 2.8+, NumPy (runs on CPU or any CUDA GPU).
- **Fused Blackwell NVFP4 kernels (`csrc/morse*`, `csrc/quartet2*`)**: NVIDIA Blackwell GPU (`sm_100a`, e.g., B200 / B300) with CUDA 12.8+ / 13.x toolkit (`nvcc` supporting `sm_100a`). Kernels are JIT-compiled on first use via `torch.utils.cpp_extension.load`.
- **Full LLM pretraining stack** (tested versions from our experiments):
  - NVIDIA Transformer Engine `2.20.2`
  - Megatron Core `0.19.2` / Megatron Bridge `0.6.2`
  - Transformers `5.12.1`
  - `flash-linear-attention` (`fla`, for Qwen3.5 Gated DeltaNet)
  - `lm-eval` `0.4.13` (for zero-shot downstream evaluation)

Install the package in editable mode:

```bash
pip install -e ".[dev]"
# Optional extras for data preparation, downstream eval, and plotting:
pip install -e ".[data,eval,plot,dev]"
```

Run the CPU test suite to verify your installation:

```bash
pytest
```

---

## Drop-In Quickstart (1-Line PyTorch & Blackwell Integration)

### 1. Any GPU or CPU (Exact NVFP4 Simulation — No Blackwell Required)

Test Morse-4d's exact forward and unbiased backward behavior on **any** PyTorch or Hugging Face model on CPU, Apple Silicon, H100, or A100:

```python
import torch.nn as nn
from morse_nvfp4 import MorseLinear, patch_linear

# Option A: convert every nn.Linear in an existing model in 1 line (preserves state_dict keys)
summary = patch_linear(model, rule="4d")  # skips lm_head / embeddings by default

# Option B: use MorseLinear directly
layer = MorseLinear(1024, 4096, rule="4d")
```

### 2. NVIDIA Blackwell (`sm_100a`) — Fused CUDA Kernels + Transformer Engine

```python
from morse_nvfp4 import patch_transformer_engine

# x has shape (batch, seq_len, hidden) in BF16
with patch_transformer_engine(te_model, tokens=x.shape[0] * x.shape[1], rule="4d"):
    loss = te_model(x).sum()
    loss.backward()
```

Or run the 1-command Blackwell starter check (verifies unbiasedness, JIT-compiles `tcgen05` kernels, checks numerical agreement, and times Llama-3.1 linear layers):

```bash
morse-b200-quickstart
```

### 3. Stress-Test Any NVFP4 Quantizer (`morse-bench`)

Compare built-in recipes or your own custom Python quantizer against the theoretical unbiased NVFP4 floor (`omega = 6.64e-3`, GEMM `phi = 13.33e-3`) across Gaussian tensors (Table 1) and the five 128-value distributions from Table 2 (Gaussian, Student-t(3), 40-sigma spike, 4-nonzero sparse, one-hot):

```bash
# Built-in comparison scorecard (runs on CPU or CUDA)
morse-bench --draws 2048

# Benchmark your own custom quantizer function `def my_encode(x): ...`
morse-bench --encoder path/to/my_quant.py:my_encode --markdown
```

### 4. Interactive Derivation Notebook

Open [`notebooks/derive_morse_from_scratch.ipynb`](notebooks/derive_morse_from_scratch.ipynb) to derive and verify Morse-4d in ~60 lines of pure PyTorch (runs on free Google Colab CPU/T4).

### 5. Low-Level Reference API

You can inspect and test the Morse encoder math directly on CPU or GPU without Megatron or Transformer Engine:

```python
import torch
from morse_nvfp4 import morse

x = torch.randn(4096, 128)  # 4,096 blocks of length 128
# 1. Sample random block-diagonal Haar(64) x 2 orthogonal rotation
R = morse.rotations(1, device=x.device, block=64)[0]
y = x @ R

# 2. Sample one power-of-two tensor-scale dither U ~ Uniform[0, 1)
u = torch.rand(1)
q = morse.dequantize_rows(y, u, rule="4d") / morse.CONSTANTS["4d"]

# 3. Rotate back to the original frame
x_hat = q @ R.T
rel_mse = (x_hat - x).square().sum() / x.square().sum()
print(f"Morse-4d single-draw relative MSE: {rel_mse:.6f}")
```

---

## Reproducing the Experiments

### 1. Data Preparation (DCLM-baseline-1.0)

We sample raw parquet files from [`mlfoundations/dclm-baseline-1.0-parquet`](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0-parquet) (pinned revision `817d6752765f6a41261085171dd546b104f60626`) using deterministic lexically-stratified midpoint selection, tokenize into flat `int32` shards, and build fixed held-out evaluation panels.

```bash
# Step 1: Download a deterministic stratified subset of DCLM parquet files
# (Adjust --train-files to cover your target token budget; 512 train + 8 val files covers 100 tpp)
python -m morse_nvfp4.prepare_data fetch-dclm \
  --output-root data/dclm-raw \
  --train-files 512 \
  --validation-files 8

# Step 2: Tokenize for a supported model (qwen3.5-0.8b, llama3.2-1b, or gemma3-1b)
python -m morse_nvfp4.prepare_data tokenize \
  --raw-root data/dclm-raw \
  --output-root data/qwen35-tokens \
  --model qwen3.5-0.8b \
  --train-tokens 20000000000 \
  --validation-tokens 67108864

# Step 3: Build fixed held-out evaluation panels (256-sequence in-run + 1,024-sequence final panel, length 8,192)
python -m morse_nvfp4.heldout \
  --dataset-root data/qwen35-tokens \
  --raw-root data/dclm-raw \
  --output data/qwen35-heldout \
  --model qwen3.5-0.8b
```

### 2. Controlled 20-tpp Pretraining Ablations

All 13 arms for Qwen3.5-0.8B (Muon and AdamW), Llama-3.2-1B (Muon), and Gemma-3-1B (Muon) live under `configs/`. Launch any config on 4 Blackwell GPUs with `morse_nvfp4.train`:

```bash
# Example: Morse-4d (100% NVFP4, zero BF16 fallback layers) on Qwen3.5-0.8B with Muon
python -m morse_nvfp4.train \
  --config configs/qwen3_5_0.8b/muon/morse_4d.json \
  --run-dir runs/qwen35-muon-morse-4d \
  --dataset-manifest data/qwen35-tokens/manifest.json \
  --heldout-panels data/qwen35-heldout/manifest.json \
  --gpus 4

# Example: NVIDIA mixed NVFP4 baseline (last 4 layers in BF16) on Qwen3.5-0.8B with AdamW
python -m morse_nvfp4.train \
  --config configs/qwen3_5_0.8b/adamw/nvidia_mixed.json \
  --run-dir runs/qwen35-adamw-nvidia-mixed \
  --dataset-manifest data/qwen35-tokens/manifest.json \
  --heldout-panels data/qwen35-heldout/manifest.json \
  --gpus 4

# Example: Llama-3.2-1B or Gemma-3-1B
python -m morse_nvfp4.train \
  --config configs/llama3_2_1b/muon/morse_4d.json \
  --run-dir runs/llama32-muon-morse-4d \
  --dataset-manifest data/llama32-tokens/manifest.json \
  --heldout-panels data/llama32-heldout/manifest.json \
  --gpus 4
```

Use `--dry-run` to validate the resolved config and print the `torchrun` command without launching GPUs.

### 3. Higher-Precision Warm-up Branches

To reproduce the BF16 / MXFP8 100-update warm-up study on Qwen3.5-0.8B:

```bash
# 1. Run 100 updates in BF16 (or warmup_100_mxfp8.json for MXFP8)
python -m morse_nvfp4.train \
  --config configs/qwen3_5_0.8b/warmup/warmup_100_bf16.json \
  --run-dir runs/qwen35-warmup-bf16 \
  --dataset-manifest data/qwen35-tokens/manifest.json \
  --gpus 4

# 2. Branch into full NVFP4 Morse-4d at update 100
python -m morse_nvfp4.train \
  --config configs/qwen3_5_0.8b/muon/morse_4d.json \
  --run-dir runs/qwen35-warmup-bf16-to-morse-4d \
  --dataset-manifest data/qwen35-tokens/manifest.json \
  --warmup-branch-from runs/qwen35-warmup-bf16 \
  --branch-step 100 \
  --gpus 4
```

### 4. Long-Horizon WSD Runs (25, 50, and 100 tpp)

Train the 100-tpp (75.2B tokens, 35,877 updates) WSD parent run, then branch the 25-tpp (branch at step 7,100) and 50-tpp (branch at step 14,300) decay horizons from its stable-phase checkpoints:

```bash
# 100 tpp parent (repeat for 100tpp_bf16.json and 100tpp_nvidia_mixed.json)
python -m morse_nvfp4.train \
  --config configs/qwen3_5_0.8b/long_horizon/100tpp_morse_4d.json \
  --run-dir runs/qwen35-100tpp-morse-4d \
  --dataset-manifest data/qwen35-tokens/manifest.json \
  --heldout-panels data/qwen35-heldout/manifest.json \
  --gpus 4

# 50 tpp decay branch (starts at step 14,300 -> ends at step 17,939)
python -m morse_nvfp4.train \
  --config configs/qwen3_5_0.8b/long_horizon/50tpp_morse_4d.json \
  --run-dir runs/qwen35-50tpp-morse-4d \
  --dataset-manifest data/qwen35-tokens/manifest.json \
  --heldout-panels data/qwen35-heldout/manifest.json \
  --decay-branch-from runs/qwen35-100tpp-morse-4d \
  --branch-step 14300 \
  --gpus 4

# 25 tpp decay branch (starts at step 7,100 -> ends at step 8,970)
python -m morse_nvfp4.train \
  --config configs/qwen3_5_0.8b/long_horizon/25tpp_morse_4d.json \
  --run-dir runs/qwen35-25tpp-morse-4d \
  --dataset-manifest data/qwen35-tokens/manifest.json \
  --heldout-panels data/qwen35-heldout/manifest.json \
  --decay-branch-from runs/qwen35-100tpp-morse-4d \
  --branch-step 7100 \
  --gpus 4
```

### 5. Held-Out Evaluation, Gradient Diagnostics & Downstream Benchmarks

```bash
# Evaluate a saved checkpoint on the held-out BF16 (and NVFP4) panel
torchrun --nproc_per_node=4 -m morse_nvfp4.evaluate_checkpoint \
  --stage runs/qwen35-100tpp-morse-4d \
  --step 35877 \
  --heldout-panels data/qwen35-heldout/manifest.json \
  --output eval/heldout-morse-4d-35877

# Measure gradient bias & variance moments at a checkpoint (8 independent draws)
torchrun --nproc_per_node=1 -m morse_nvfp4.diagnose_checkpoint \
  --stage runs/qwen35-100tpp-morse-4d \
  --step 1000 \
  --heldout-panels data/qwen35-heldout/manifest.json \
  --draws 8 \
  --output eval/diag-morse-4d-1000

# Export Megatron DCP checkpoints to HuggingFace safetensors
# exports.json is a JSON list of {"label", "stage", "step", "native_heldout", "heldout_panels"} entries
python -m morse_nvfp4.export_hf \
  --list exports.json \
  --output exports/qwen35-100tpp-hf

# Run zero-shot lm-eval suite (ARC-C/E, HellaSwag, LAMBADA, OpenBookQA, PIQA, SciQ, WinoGrande)
python -m morse_nvfp4.downstream run \
  --exports exports/qwen35-100tpp-hf \
  --labels 100tpp-bf16 100tpp-nv-mixed 100tpp-morse-4d \
  --output eval/downstream-100tpp

# Compute paired bootstrap and McNemar contrasts vs BF16
python -m morse_nvfp4.downstream summary \
  --results eval/downstream-100tpp \
  --labels 100tpp-bf16 100tpp-nv-mixed 100tpp-morse-4d \
  --output eval/downstream-100tpp/summary.json
```

### 6. Static Quantization Studies & Linear-Layer Speed Benchmarks

```bash
# MS-EDEN -> Morse-4d bridge, n-scale sweep, least-squares rules, and rotation search (CPU or CUDA)
python -m morse_nvfp4.experiments.morse_bridge --output out/bridge --device cuda

# Shared-row best-of-K rotation search (R in {1, 16, 256, 4096})
python -m morse_nvfp4.experiments.rotation_shared --output out/rotation-shared.json --device cuda

# Non-convex piecewise-quadratic microscale error envelope (CPU)
python -m morse_nvfp4.experiments.nonconvex_group --output out/nonconvex.json --plot out/nonconvex.png

# Calibration, scale-shift flatness, structured bias battery, and captured real GEMMs (Blackwell)
python -m morse_nvfp4.experiments.morse_check --output out/morse-check

# Static component ablations (rotation, shift, 1d vs 4d, MS-EDEN, NVIDIA stock) (Blackwell)
python -m morse_nvfp4.experiments.morse_ablation_check --output out/morse-ablation

# CUDA microscale-search thread layouts & least-squares SASS/timing lab (Blackwell)
python -m morse_nvfp4.experiments.scale_search_lab --output out/scale-search-lab --check 2048x8192

# Dense Llama-3.1 8B / 70B / 405B linear-layer speed benchmark vs BF16, MXFP8, NVFP4, Quartet II (Blackwell)
python -m morse_nvfp4.experiments.layer_speed \
  --output out/layer-speed \
  --models llama3.1-8b,llama3.1-70b,llama3.1-405b \
  --rounds 3
```

---

## Citation

If you find Morse useful in your research, please cite:

```bibtex
@article{counathe2026morse,
  title={Morse: Full NVFP4 Pretraining with Near-Optimal Unbiased Gradients},
  author={Counathe, Vincent and Hartmann, David and Li, Chuan and De Sa, Christopher},
  year={2026},
  url={https://morse-nvfp4-pretraining.github.io/}
}
```

## License

This project is released under the **Apache License 2.0** (see [LICENSE](LICENSE)). Third-party attribution for adapted Quartet II CUDA sources is documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
