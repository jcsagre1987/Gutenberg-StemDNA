# Gutenberg StemDNA

**CPU-Native 7-Layer Unified SSM + Attention + HR-VAE + Latent CFM Architecture**

- **Author:** Juan Carlo Sagre
- **License:** Apache-2.0 (`Copyright 2026 Juan Carlo Sagre`)
- **Latest Milestone Checkpoint:** `gutenberg_stemdna_curriculum-v55-v5.pt` (`156.48 MB` | `40,392,329` parameters | Stage `25` | `0.9722` Mean Curriculum Retention)
- **Hardware Policy:** Training / Re-training = `x86_only` | Inference / Evaluation = `x86_arm_risc`

---

## Overview

**Gutenberg StemDNA** is a CPU-native multimodal and multilingual architecture designed to train and run on consumer x86 CPUs (such as an AMD Ryzen 5 4600G 6C/12T) without requiring GPUs or CUDA kernels. Instead of a growing transformer KV cache or decaying state-space memory, it interleaves **90%-capped sliding-window Attention** with **Decay-Free Surprise SSM** layers over **1.58-bit ternary (`BitLinear158`)** weights, stacking new skills via **Stage-Gated Modular C-LoRA** with zero catastrophic forgetting.

### Key Architectural Components

1. **7-Layer Unified Topology (`attn,ssm,attn,ssm,attn,ssm,attn`):**
   - **Attention Layers (`1, 3, 5, 7`):** Offset-aware RoPE retrieval with a **90%-capped KV cache** (`kv_cache_ratio=0.10`, keeping the most recent 10% window for $O(1)$ bounded memory) and zero-initialized VSA role-filler binding.
   - **SSM Layers (`2, 4, 6`):** Decay-free surprise-modulated associative delta-rule memory ($e_t = v_t - S k_t$) with soft Frobenius state-norm bounding.
2. **1.58-Bit Ternary Compute (`BitLinear158`):** Ternary weights $\{-1, 0, +1\}$ with 8-bit absmax Straight-Through Estimator (STE) activations, `RMSNorm`, and $\text{ReLU}^2$ feed-forward blocks.
3. **Stage-Gated Modular C-LoRA:** Trains each curriculum unit through Phase A (`70%` freeze gate) $\rightarrow$ Phase B (`CLoRAModule` refinement to `100%`) $\rightarrow$ Combine & Freeze, routing adapters per `stage_key` so prior capabilities remain locked.
4. **Native `768×768` Vision Pipeline (Stage 25):**
   - **`HRVAE256` (`vae_2d_768_hr`):** `8×` Hybrid PixelShuffle + Bilinear VAE (`96×96×32` latents, `recon_mse = 0.00012`).
   - **`CFMVelocityHead` (`cfm_latent_768_hr_head`):** `2×2`-patchified `2,304`-token (`48×48` grid) `256`-dim Conditional Flow Matching head with FiLM + multi-scale spatial mixing (`~1.37–2.26 s/image` at `12` Heun steps on 6 CPU threads).
   - **Post-Backbone `TextCondAdapter` (`stage_cond_adapters`):** Maps natural unseen text paraphrases onto canonical conditioning anchors (`anchor_cos = 0.9998`, `paraphrase_cos = 0.9988`).
5. **Provenance Hooks:** `SynthID+AudioSeal+C2PA-v2.5` metadata and deterministic watermark support.

---

## Project History (20 Dec 2026 – 29 Dec 2026)

| Date / Window | Version / Milestone | Key Breakthrough & Benchmark |
| :--- | :--- | :--- |
| **20 Dec 2026 (~05:51 AM Manila / UTC+8)** | **Deep Research Synthesis** | Synthesized BitNet `b1.58`, Gated DeltaNet, Mamba-2 SSD, Titans, C-LoRA, and PEARL into a unified CPU-native memory blueprint. |
| **20 Dec 2026 (~12:43 PM Manila)** | **`gutenberg_stemdna.py` & `gutenberg_stemdna_train.py` (Stage 0)** | Built the 1.58-bit unified engine (`1,540,696` params, `5.90 MB`), achieving `5.27 ms/token` (`~190 tok/s`) on a 6C/12T x86 CPU. |
| **20 Dec 2026** | **Curriculum `v1` – `v6`** | Diagnosed shared-head forgetting (`14.58%`) and `PAD_ID` pooling dilution; introduced **Stage-Gated Modular C-LoRA** in `v6`, locking Stages `1–3` at `100.00%` with zero forgetting. |
| **20 Dec 2026** | **Arithmetic Sub-Levels (`v7` – `v10`)** | Split Stage 4 into `4.1`–`4.7`; added per-unit scoped orthogonality (`v9`), `content_eq` pooling, residual `id_proj`, and 15-step linear warmup (`v10`). |
| **20–21 Dec 2026** | **5-Layer Unified (`v11` – `v22`)** | Designed `attn,ssm,attn,ssm,attn` (`v11`), added 90%-capped KV cache (`v18`) and `FactorizedSlotReadout` (`v22`), completing all **13 text units** at **`0.9968` Mean Text ID Acc** (`5.86M` params). |
| **21 Dec 2026** | **7-Layer Multimodal (`v23`)** | Lossless `--expand-5-to-7` (`attn,ssm,attn,ssm,attn,ssm,attn`) + 2D/1D/3D pos embeds + `CFMVelocityHead` (`Image`, `Audio`, `Video`), reaching **`0.9974` Mean Text ID Acc** across **16 units** (`8.17M` params). |
| **21–28 Dec 2026** | **Multilingual, Drama & HR-VAE (`v24` – `v54-v4`)** | Scaled through 12-language Global (`Stages 10–11`), Cross-Modal & AI Drama Director (`Stages 12–13`), and Causal/Hybrid HR-VAE + Latent CFM from `32×32` (`Stage 14`) up to native `768×768` (`Stage 25`). |
| **28–29 Dec 2026** | **`v55` → `v55-v5` & Foundational Records 14** | Upgraded `CFM-768-HR` to `2×2` patchify (`2,304` tokens, `256`-dim fast head) cutting `ema_cfm_mse` to `0.0020–0.0021` at `12` Heun steps (`1.37–2.26 s/image`); added post-backbone `TextCondAdapter` (`v55-v5`) for `0.996–1.000` unseen prompt routing; cleaned workspace and archived **Foundational Records 14** (`0.9722` mean retention, `0.8884` exhaustive mean across 26 suites). |

---

## Prerequisites

### 1. Hardware
- **Training / Re-training:** x86-64 CPU with AVX2 support (validated on **AMD Ryzen 5 4600G**, 6 cores / 12 threads, DDR4).
- **Inference / Evaluation:** Portable across x86-64, ARM, and RISC-V CPUs (`--mode eval`, `--mode infer`, `--mode generate`).

### 2. Software
- **Python:** `3.10+` (validated on Python `3.12`)
- **Packages:** `torch` (CPU build), `numpy`, `pillow`

```bash
pip install torch numpy pillow
```

### 3. Recommended CPU Environment Tuning (Windows PowerShell)
Pinning physical cores and disabling NNPACK avoids SMT contention and cross-CCX bouncing on Ryzen CPUs:

```powershell
$env:OMP_NUM_THREADS="6"
$env:MKL_NUM_THREADS="6"
$env:OMP_PROC_BIND="TRUE"
$env:OMP_PLACES="cores"
$env:TORCH_ENABLE_NNPACK="0"
```

*(On Linux/macOS, export `OMP_NUM_THREADS=6`, `MKL_NUM_THREADS=6`, `OMP_PROC_BIND=TRUE`, `OMP_PLACES=cores`, `TORCH_ENABLE_NNPACK=0`.)*

### 4. Workspace Layout
Running any script automatically initializes the workspace directories under `--work-dir` (defaults to current directory):

```text
.
├── datasets/              # Curriculum JSONL chunks, curated real-image JSONL, latent caches
├── models/                # Saved .pt checkpoints
├── evaluations/           # curriculum_eval_*.csv and .json
├── reports/               # curriculum_report_*.md
├── generated_samples/     # Generated PNGs, WAVs, filmstrips, and VAE recon checks
└── foundational_records/  # Immutable foundational_record_XX.md & .json archives
```

---

## Curating Datasets (`real_image_curator.py`)

For Stage 15+ vision and `768×768` HR-VAE / CFM training, `real_image_curator.py` filters raw image folders and generates a provenance-tagged JSONL manifest.

### Filters Enforced
1. **Resolution & Aspect Ratio:** Drops images below `--min-res` (short side) or exceeding `--max-aspect`.
2. **CPU Aesthetic & Technical Quality (`--min-aesthetic`):** Scores sharpness (Laplacian energy), contrast, colorfulness, and exposure balance (`0–10`).
3. **Deduplication:** Perceptual `dHash` exact-near check + `512-d` SSCD-style multi-scale descriptor cosine similarity (`--sscd-cos 0.75`).
4. **Captions & Provenance:** Reads optional matching `<image_name>.txt` caption files (falls back to cleaned filename) and attaches `C2PA-v2.5` + `SynthID+AudioSeal` metadata.

### Usage

```powershell
# Test with built-in demo dataset
python .\real_image_curator.py --make-demo --input-dir .\raw_images --out-jsonl .\datasets\curated_demo.jsonl

# Curate a custom image folder for high-resolution training
python .\real_image_curator.py `
  --input-dir .\raw_images `
  --out-jsonl .\datasets\curated_real_images.jsonl `
  --min-res 512 `
  --max-aspect 2.0 `
  --min-aesthetic 3.5 `
  --sscd-cos 0.75
```

---

## Training From Scratch (Creating a New Checkpoint)

Use `gutenberg_stemdna_curriculum_train-v55-v5.py` to build a new checkpoint from scratch through the full curriculum.

### Step 1 — Initialize Stage 0 Open Weights

```powershell
python .\gutenberg_stemdna_curriculum_train-v55-v5.py `
  --mode train_open_weights `
  --output-model gutenberg_stemdna_open_weights.pt
```

### Step 2 — Train 5-Layer Foundational Curriculum (Stages `1` – `6`)
Train the symbolic, sequence, sorting, compositional (`3.5`), arithmetic (`4.1`–`4.7`), logic (`5`), and spatial (`6`) units sequentially or via `--stage`:

```powershell
python .\gutenberg_stemdna_curriculum_train-v55-v5.py `
  --mode train_curriculum `
  --base-model gutenberg_stemdna_open_weights.pt `
  --output-model gutenberg_stemdna_base5.pt `
  --stage 1,2,3,3.5,4.1,4.2,4.3,4.4,4.5,4.6,4.7,5,6 `
  --samples-per-stage 80 `
  --max-steps-phase 800
```

### Step 3 — Expand 5 → 7 Layers & Train Multimodal / Multilingual / Drama Units (`7` – `13`)

```powershell
python .\gutenberg_stemdna_curriculum_train-v55-v5.py `
  --mode train_curriculum `
  --resume-from gutenberg_stemdna_base5.pt `
  --output-model gutenberg_stemdna_7layer.pt `
  --expand-5-to-7 `
  --stage 7,8,9,10,11,12,13
```

### Step 4 — Train Latent VAE & High-Resolution `768×768` Stages (`14` – `25`)
Train the remaining curriculum stages with your curated JSONL, then pre-train/refine `VAE-768-HR` and `cfm_latent_768_hr_head`:

```powershell
# Advance curriculum stages 14..25
python .\gutenberg_stemdna_curriculum_train-v55-v5.py `
  --mode train_curriculum `
  --resume-from gutenberg_stemdna_7layer.pt `
  --output-model gutenberg_stemdna_stage25.pt `
  --curated-jsonl .\datasets\curated_real_images.jsonl `
  --stage 14,15,16,17,18,19,20,21,22,23,24,25

# Pre-train / polish 768x768 8x Hybrid HR-VAE (use micro-batch + grad accumulation for L3 cache)
python .\gutenberg_stemdna_curriculum_train-v55-v5.py `
  --mode train_vae768 `
  --resume-from gutenberg_stemdna_stage25.pt `
  --output-model gutenberg_stemdna_vae768.pt `
  --curated-jsonl .\datasets\curated_real_images.jsonl `
  --vae-pretrain-steps 400 `
  --micro-batch-size 4 `
  --grad-accum-steps 7

# Train 2x2-patchified 2304-token CFM-768-HR + TextCondAdapter (keeping VAE-768-HR frozen)
python .\gutenberg_stemdna_curriculum_train-v55-v5.py `
  --mode refine_768 `
  --resume-from gutenberg_stemdna_vae768.pt `
  --output-model gutenberg_stemdna_final.pt `
  --curated-jsonl .\datasets\curated_real_images.jsonl `
  --vae-pretrain-steps 0 `
  --cfm64-pretrain-steps 2000 `
  --batch-size 28 `
  --lr 0.0008
```

---

## Inference & Generation

### Native `768×768` Custom Prompt Generation

```powershell
python .\gutenberg_stemdna_curriculum_train-v55-v5.py `
  --mode generate `
  --resume-from gutenberg_stemdna_curriculum-v55-v5.pt `
  --curated-jsonl .\datasets\curated_04_combine_group.jsonl `
  --gen-steps 12 `
  --gen-solver heun `
  --cfg-scale 1.0 `
  --gen-prompt "3D shaded sphere; transparent wireframe cube; flat hexagon; 3D shaded torus"
```

### Curated Dataset Reconstruction & Generation Check

```powershell
python .\gutenberg_stemdna_curriculum_train-v55-v5.py `
  --mode generate `
  --resume-from gutenberg_stemdna_curriculum-v55-v5.pt `
  --curated-jsonl .\datasets\curated_04_combine_group.jsonl `
  --gen-steps 12 `
  --gen-solver heun `
  --cfg-scale 1.0 `
  --include-recon
```

### Standard Evaluation / Text Inference

```powershell
python .\gutenberg_stemdna_curriculum_train-v55-v5.py `
  --mode eval `
  --resume-from gutenberg_stemdna_curriculum-v55-v5.pt
```

---

## Foundational Evaluation & Archiving (`foundational_capabilities_eval-v13.py`)

Run the full retention + exhaustive combinatorial probe suite (`Stages 1–19` + curriculum units `1–25`) and write an immutable archive record to `.\foundational_records\`:

```powershell
python .\foundational_capabilities_eval-v13.py `
  --trainer gutenberg_stemdna_curriculum_train-v55-v5.py `
  --model gutenberg_stemdna_curriculum-v55-v5.pt
```

### Baseline Benchmark (`Foundational Records 14` — `v55-v5.pt`)
- **Mean Curriculum Retention Accuracy:** **`0.9722`** across all 32 units
- **Mean Exhaustive Probe Accuracy:** **`0.8884`** across 26 exhaustive suites
- **100% (`1.0000`) Suites:** Identity (`8/8`), Sequence (`16/16`), Matching & Sorting (`32/32`, `24/24` unseen), Division (`40/40`), Fraction (`24/24`), Ratio (`96/96`, `5/5` unseen), Logic (`232/232`, `108/108` unseen), Spatial (`8/8`), Multilingual Core (`96/96`), Multilingual Global (`192/192`), Cross-Modal CFM (`480/480`, `224/224` unseen), Stage 14 (`96/96`), Stage 17 (`192/192`), and Stage 19 (`192/192`).
- **Native High-Res Units:** `0.9375` (`256×256`), `0.9531` (`384×384`), `0.9531` (`512×512`), `0.8906` Text ID / `1.0000` Image ID (`768×768`).

---

## Helpful Tips & Troubleshooting

- **Fast CFM Iteration:** `refine_768` caches normalized `96×96×32` frozen VAE latents to `datasets/vae_latent_cache_*.pt`. Keep `--vae-pretrain-steps 0` when only iterating on `cfm_latent_768_hr_head` or `TextCondAdapter`.
- **Speed vs. Quality:** `12` Heun steps at `--cfg-scale 1.0` gives `~1.37–2.26 s/image` at `768×768` on 6 CPU threads. Use `--no-refine` to inspect raw VAE/CFM output without post-processing.
- **CPU Thread Contention:** Always keep `TORCH_ENABLE_NNPACK=0` and `OMP_NUM_THREADS` matched to physical cores (not logical SMT threads) on Windows/Zen 2 CPUs.
- **Next Phase (Phase 2):** Expanding `768×768` datasets beyond the 28 canonical shapes to color images, multi-object compositions, and AI Drama storyboard frames with a light `VAE-768-HR` color/texture adaptation pass.

---

## License

```text
Copyright 2026 Juan Carlo Sagre

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
