# AI Handoff — Setup, Environment, Data & Run Guide

Last updated: 2026-12-31
Repository: <https://github.com/SamerlaDeekshith/InstanceVG-.git> (branch `main`)

This document is the single starting point for a new contributor or an AI agent
(Claude, Codex, Gemini, etc.) to set up and run everything in this repository.
It links the three places where the project lives:

| Resource | URL / ID | What is there |
| --- | --- | --- |
| **GitHub** | <https://github.com/SamerlaDeekshith/InstanceVG-.git> | Code, configs, docs, annotations (gzipped), trained checkpoints/results that fit under 100 MB, and the `InstanceVG/` codebase |
| **Hugging Face dataset** | <https://huggingface.co/datasets/deekshith09/InstanceVG-COCO> | The 82,783 COCO `train2014` JPG images (~13.7 GB, sharded), annotations, and the oversized `Dataset/` files (`instances.json` + 8 full feature caches, ~5.1 GB) |
| **Google Drive folder** | <https://drive.google.com/drive/folders/1xXR3vxuU6xmUpgmqYInC2yvBymfBbJEi?usp=sharing> (ID `1xXR3vxuU6xmUpgmqYInC2yvBymfBbJEi`) | Original full `Dataset/` + `Scripts/` (~5.4 GB), including 9 files too large for GitHub |

How they connect (there is no server/webhook; the link is implemented by scripts
and config in this repo):

- `scripts/download_images.py` — downloads the COCO images + annotations from Hugging Face into a local dataset folder.
- `scripts/upload_images_to_hf.py` — uploads a local image/annotation folder back to Hugging Face (owner only, needs a token).
- `scripts/download_oversized.py` — downloads the 9 oversized `Dataset/` files (git-ignored because >100 MB) from Hugging Face (`Dataset/...` paths), with `--source drive` as fallback.
- `scripts/download_from_drive.py` — downloads the same 9 oversized files directly from the public Drive folder (used by `download_oversized.py --source drive`).
- `scripts/bootstrap_dataset.py` — one-shot helper that prepares both local pipelines from the files already in the repo, and optionally calls the HF/Drive download helpers.
- `.env.example` — documents the shared links/repo IDs and all path environment variables (copy to `.env`; never commit `.env`).

> **Security:** `.env` is git-ignored. Do not commit real `HF_TOKEN`/GitHub
> tokens to this public repo. Public downloads need no token.

### Latest status (updated 2026-12-31, after training audit)

- **Dataset:** complete — all 82,783 COCO JPGs + annotations are on Hugging Face,
  and the 9 oversized `Dataset/` files (`instances.json` + 8 full feature caches)
  are uploaded under `Dataset/` on the same HF repo (Drive remains a mirror).
  `python scripts/download_oversized.py` restores them.
- **Training:** NOT fully complete. Full candidate-selection runs are done for
  MobileNetV4 (with/without category), ResNet-18, EfficientNet-B0 (+BiGRU) and two
  fine-tunes; ensemble results exist. Still pending on GPU: **full `yolo26n_bigru`**,
  **`mobilevit_tinybert`**, **fine-tune `mobilenetv4_bigru`**, **fine-tune
  `mobilenetv4_mobilebert`**, and the **`InstanceVG/` pipeline** runs. Details and
  exact commands are in section 6.6.
- **Local machine:** CPU-only (no CUDA), so the remaining full runs require a GPU
  (e.g. Colab T4). The earlier session did not execute training; it copied the
  existing Drive results into `Dataset/`.
- **HF token:** active and needed for the rest of the project (uploading results /
  caches). Do not revoke it until project completion. Keep it out of committed
  files; set it locally in `.env` or `HF_TOKEN`.

---

## 1. What is in this repository

Two related but separate projects are included:

### A. Root RefCOCO candidate-selection / hybrid pipeline (`scripts/` + `Dataset/`)

Copied from the Drive folder. This is the main experiment code for the
candidate-selection protocol (ground-truth COCO boxes as candidates):

- `scripts/RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT.py` — base script (feature caching, candidate dataset, model, training loop). Usually imported by the runners below, not run directly.
- `scripts/RefCOCO_Run_Hybrid_Models.py` — runner for the hybrid architectures (`mobilenetv4_mobilebert`, `resnet18_bigru`, `efficientnet_distilbert`, `mobilenetv4_bigru`, `efficientnet_bigru`, `mobilevit_tinybert`).
- `scripts/RefCOCO_Run_YOLO26n.py` — adds the YOLO26n backbone and runs `yolo26n_bigru`.
- `scripts/RefCOCO_Ensemble.py` — evaluates single models and top-3/all-4 ensembles from saved checkpoints + feature caches (no images needed, no new training).
- `scripts/RefCOCO_FineTune_Backbone.py` — fine-tunes the vision backbone on RefCOCO (needs GPU + images, builds a local crop cache).
- `scripts/yolo26n.pt` — COCO-pretrained YOLO26n weights (5.5 MB).
- `scripts/run_refcoco.py` — **wrapper** (added for the repo) that loads `.env`, sets `EIVG_DATASET_DIR`, auto-detects images and runs any `RefCOCO_*.py` script. Use this; the original scripts still contain a hard-coded path from the author's machine when run directly.
- `scripts/bootstrap_dataset.py`, `scripts/download_from_drive.py`, `scripts/_repo_env.py` — setup helpers.
- `scripts/download_images.py`, `scripts/upload_images_to_hf.py` — Hugging Face image sync.
- `Dataset/` — trained checkpoints (`CandidateSelection_best_*.pth`, `FT_best_*.pth`), metrics/histories (`*.csv`), probabilities (`*.npz`), and the small quick feature caches.
- `refcoco_records.json` (root and `Dataset/` copy) — 142,210 referring-expression records.
- `refcoco/instances.json.gz` — gzipped COCO instances (120 MB uncompressed; identical to the Drive `Dataset/instances.json`); `refcoco/refs(unc).p`, `refcoco/refs(google).p`.

### B. `InstanceVG/` project (`src/`, `configs/`, docs)

Copied from the local `OneDrive/Pictures/MAJOR PROJECT/Instance VG` project —
code, configs, docs and requirements only (`.venv/`, `models/`, `data/`,
`results/`, `logs/` and `yolo26n.pt` were intentionally not committed):

- `InstanceVG/src/hybrid/` — candidate-based runner (`candidate_run.py`, `candidate_models.py`, `candidate_data.py`, `candidate_compare.py`, `feature_cache.py`, `preprocess_report.py`) and direct-box hybrid runner (`run.py`, `models.py`, `data.py`, `compare.py`).
- `InstanceVG/src/*.py` — earlier/legacy v2/v3/ONNX/quantization/visualization scripts (kept for reference; they expect checkpoints/data not in this repo).
- `InstanceVG/configs/colab_experiments.json` — default candidate experiment config.
- `InstanceVG/run_all_experiments.ps1` (Windows) and `InstanceVG/run_colab_experiments.sh` (Linux/Colab).
- `InstanceVG/requirements-hybrid.txt`, `requirements-colab.txt`, `requirements.txt`.
- `InstanceVG/README.md` — original project README with the full experiment description and commands.

Generated/ignored folders that do **not** exist until created locally:
`Dataset/instances.json`, the 8 large `Dataset/feature_cache/*.pt` files,
`Dataset/ft_cache/`, `InstanceVG/data/`, `InstanceVG/results/`,
`InstanceVG/models/`, `InstanceVG/logs/`.

---

## 2. Prerequisites

- **Python:** 3.11 recommended (the local project used a 3.11 venv; the helper scripts were also tested on Python 3.13). Git.
- **GPU:** strongly recommended; full training/fine-tuning is impractically slow on CPU. `RefCOCO_FineTune_Backbone.py` requires CUDA unless `--allow-cpu` is passed. The original runs used a Colab T4-class GPU.
- **Disk:** repo checkout is ~620 MB; COCO images ~13.7 GB (+ ~20 GB free recommended during download); fine-tune crop cache ~15 GB; optional Drive feature caches ~5.1 GB. Budget **50 GB+ free** for a full end-to-end run.
- **RAM:** 16 GB+ recommended.
- **Internet:** access to GitHub, Hugging Face (`deekshith09/InstanceVG-COCO`), Google Drive, and model hubs used by `timm`/`transformers`/`ultralytics` (pretrained weights are downloaded on first use).
- **Tokens:** GitHub push credentials (PAT/credential manager). Hugging Face token only for private/upload operations (`hf auth login` or local `.env` `HF_TOKEN`). Public downloads require no token.

---

## 3. Quick start (copy-paste)

### Windows PowerShell

```powershell
git clone https://github.com/SamerlaDeekshith/InstanceVG-.git
cd InstanceVG-
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env   # optional; edit paths/token only if needed
python scripts/bootstrap_dataset.py
```

### Linux / macOS / Colab shell

```bash
git clone https://github.com/SamerlaDeekshith/InstanceVG-.git
cd InstanceVG-
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env          # optional
python scripts/bootstrap_dataset.py
```

`bootstrap_dataset.py` exits non-zero if the COCO `train2014` JPG folder is not
found; that is intentional so setup failures are obvious. See section 5 for how
to get the images.

---

## 4. Environment file (`.env`)

Copy `.env.example` to `.env` only if you need overrides or an `HF_TOKEN`.
The helper scripts load `.env` without overriding variables already set in the
shell. The raw `RefCOCO_*.py` scripts do **not** read `.env` themselves — run
them through `scripts/run_refcoco.py` or export the variables in your shell.

| Variable | Purpose | Default / value |
| --- | --- | --- |
| `GITHUB_REPO` | Repository URL (metadata) | `https://github.com/SamerlaDeekshith/InstanceVG-.git` |
| `HF_REPO` | Hugging Face dataset repo ID | `deekshith09/InstanceVG-COCO` |
| `HF_ENDPOINT` | HF endpoint (metadata) | `https://huggingface.co` |
| `DRIVE_FOLDER_URL` / `DRIVE_FOLDER_ID` | Drive folder (metadata) | ID `1xXR3vxuU6xmUpgmqYInC2yvBymfBbJEi` |
| `HF_TOKEN` | HF write/private access only | empty; set locally, never commit |
| `EIVG_DATASET_DIR` | Folder with `refcoco_records.json`, `instances.json`, `feature_cache/` | `Dataset` (repo-relative) |
| `EIVG_IMAGE_DIR` | COCO `train2014` JPG folder | auto-detected by `run_refcoco.py` / `bootstrap_dataset.py` |
| `EIVG_CACHE_DIR` | Feature cache folder for `RefCOCO_*` | `Dataset/feature_cache` |
| `EIVG_FT_CACHE` | Fine-tune crop cache folder | `Dataset/ft_cache` (or `/content/ft_cache` when `/content` exists) |
| `INSTANCEVG_CONFIG` | Config for `InstanceVG/run_colab_experiments.sh` | `configs/colab_experiments.json` |
| `INSTANCEVG_IMAGE_DIR` | Images for `InstanceVG/run_colab_experiments.sh` | `/content/InstanceVG_data/train2014` |

Relative paths in `.env` are resolved relative to the repository root by
`run_refcoco.py` and `bootstrap_dataset.py`. The original scripts, if invoked
directly, expect absolute paths.

---

## 5. Data setup

### 5.1 Prepare the small/local files (always do this)

```bash
python scripts/bootstrap_dataset.py
```

It creates/verifies:

- `Dataset/instances.json` — decompressed from `refcoco/instances.json.gz` (120 MB, git-ignored).
- `Dataset/refcoco_records.json` — copied/hardlinked from root `refcoco_records.json`.
- `InstanceVG/data/processed/refcoco_records.json` and `InstanceVG/data/annotations/instances.json` — hardlinked/copied for the `InstanceVG/` pipeline.
- Finds the COCO image folder and prints recommended `.env` entries.

Useful flags: `--images PATH` (point at existing `train2014` JPG folder),
`--skip-instancevg`, `--download-images`, `--download-drive`.

### 5.2 COCO train2014 images from Hugging Face (~13.7 GB)

The JPGs are not in GitHub. Download them once:

```bash
pip install -r requirements.txt   # includes huggingface_hub
python scripts/download_images.py --output "InstanceVG Dataset"
```

This creates `InstanceVG Dataset/train2014-001/train2014/*.jpg` (82,783 JPGs
flattened from the HF `part_*/` shards) plus annotations. Then run
`python scripts/bootstrap_dataset.py` again; the sibling `InstanceVG Dataset`
folder is auto-detected. If your images live elsewhere, pass `--images PATH` or
set `EIVG_IMAGE_DIR`/`INSTANCEVG_IMAGE_DIR` in `.env`.

- Override HF repo with `--hf-repo ID`; for private repos pass `--token` or set `HF_TOKEN`.
- `scripts/download_images.py` defaults to writing `../InstanceVG Dataset` relative to the repo root.

### 5.3 The 9 oversized files omitted from GitHub (Hugging Face or Drive)

GitHub rejects files over 100 MB, so these files are git-ignored and stored on
Hugging Face under `Dataset/` (mirrored in the public Drive folder):

- `Dataset/instances.json` (120 MB) — identical to `refcoco/instances.json.gz`; `bootstrap_dataset.py` already produces it without any download.
- 8 large `Dataset/feature_cache/*.pt` files (114 MB – 1.9 GB):

  - `cand_feats_bf16_efficientnet_b0_160.pt`
  - `cand_feats_bf16_mobilenetv4_conv_small_e2400_r224_in1k_160.pt`
  - `cand_feats_bf16_mobilenetv4_conv_small_e2400_r224_in1k_160_quick.pt`
  - `cand_feats_bf16_resnet18_160.pt`
  - `cand_feats_bf16_yolo26n_160.pt`
  - `cand_feats_mobilenetv4_conv_small_e2400_r224_in1k_160_quick.pt`
  - `text_feats_bf16_distilbert_base_uncased_16.pt`
  - `text_feats_bf16_google_mobilebert_uncased_16.pt`

To restore them from Hugging Face (~5.1 GB, public, no token needed):

```bash
python scripts/download_oversized.py --list   # see status/sizes
python scripts/download_oversized.py          # downloads missing files into Dataset/
```

Drive fallback (same 9 files, public, no token needed):

```bash
python scripts/download_oversized.py --source drive
# or directly:
python scripts/download_from_drive.py --list
python scripts/download_from_drive.py
```

Alternatives:

- **Training/extraction scripts regenerate missing feature caches automatically** on first run (slower, needs the images). This is the normal path if you don't need `RefCOCO_Ensemble.py`.
- **`RefCOCO_Ensemble.py` cannot regenerate caches** (it has no images by design): it needs the four full candidate caches and full text caches above plus the checkpoints, so run `download_oversized.py` before the ensemble unless those files already exist locally. `--quick` cache files are not used by the full ensemble.

### 5.4 Sync images back to Hugging Face (owner/upload only)

```bash
pip install -r requirements.txt
hf auth login   # or set HF_TOKEN in your local .env/shell
python scripts/upload_images_to_hf.py --dataset-dir "InstanceVG Dataset"
```

The upload is batched/resumable and skips files already present. Never commit
tokens or the local dataset folder.

---

## 6. Pipeline A — `scripts/RefCOCO_*.py` (candidate selection)

Always run through the wrapper from the repository root (it loads `.env`,
auto-detects paths and changes into `scripts/` so `yolo26n.pt` is found):

```bash
python scripts/run_refcoco.py <ScriptName.py> [script args...]
```

### 6.1 Smoke test first (minutes on GPU, tiny subset)

```bash
python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model resnet18_bigru --quick
python scripts/run_refcoco.py RefCOCO_Run_YOLO26n.py --quick
```

Quick runs write files with a `_quick` suffix and are only crash checks — their
numbers are not for the paper.

### 6.2 Full runs (one model per command)

| Architecture | Command | Checkpoint / result tag |
| --- | --- | --- |
| MobileNetV4 + MobileBERT (proposed) | `python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model mobilenetv4_mobilebert` | `mobilenetv4__uncased__cat1` |
| MobileNetV4 + MobileBERT, no category labels | `... --model mobilenetv4_mobilebert --no-category` | `mobilenetv4__uncased__cat0` |
| MobileNetV4 + BiGRU | `python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model mobilenetv4_bigru` | `mobilenetv4__BiGRU__cat1` |
| ResNet-18 + BiGRU | `python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model resnet18_bigru` | `resnet18__BiGRU__cat1` |
| EfficientNet-B0 + DistilBERT | `python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model efficientnet_distilbert` | `efficientnet__uncased__cat1` |
| EfficientNet-B0 + BiGRU | `python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model efficientnet_bigru` | `efficientnet__BiGRU__cat1` |
| YOLO26n + BiGRU | `python scripts/run_refcoco.py RefCOCO_Run_YOLO26n.py` | `yolo26n__BiGRU__cat1` |
| MobileViT-S + TinyBERT | `python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model mobilevit_tinybert` | `mobilevit__tinybert__cat1` (no precomputed checkpoint in repo) |

Notes:

- `efficientnet_bigru` and `mobilevit_tinybert` are defined in the runner but have no committed checkpoints/results; running them downloads the corresponding pretrained models.
- YOLO26n must be run via `RefCOCO_Run_YOLO26n.py` (it installs the YOLO backbone hook and adds the model choice to the runner). The YOLO26n backbone is COCO-pretrained and RefCOCO val/test images are COCO images — the script's own docstring says to state that overlap in any paper.
- Full runs produce, under `Dataset/`:
  - `CandidateSelection_best_<tag>.pth`
  - `CandidateSelection_results_<tag>.csv`
  - `CandidateSelection_history_<tag>.csv`
  - `CandidateSelection_val_predictions_<tag>.csv`
- Existing committed checkpoints/tags in `Dataset/`: `mobilenetv4__uncased__cat1`, `mobilenetv4__uncased__cat0`, `mobilenetv4__uncased__cat1_quick`, `mobilenetv4__BiGRU__cat1`, `resnet18__BiGRU__cat1`, `efficientnet__uncased__cat1`, `efficientnet__BiGRU__cat1`, `yolo26n__BiGRU__cat1`, `yolo26n__BiGRU__cat1_quick`.

### 6.3 Ensemble (no training, no images)

Prerequisite: full checkpoints in `Dataset/` (already committed for the four
single models) **and** the full candidate/text feature caches (download with
`python scripts/download_from_drive.py`, ~5.1 GB).

```bash
python scripts/download_from_drive.py
python scripts/run_refcoco.py RefCOCO_Ensemble.py
```

Writes `Dataset/Ensemble_results.csv` (top-3 and all-4 ensembles recomputed
against the single-model metrics).

### 6.4 Fine-tune the vision backbone (needs GPU + images)

```bash
python scripts/run_refcoco.py RefCOCO_FineTune_Backbone.py --model resnet18_bigru --quick
python scripts/run_refcoco.py RefCOCO_FineTune_Backbone.py --model resnet18_bigru
```

Allowed `--model` values: `resnet18_bigru`, `efficientnet_distilbert`,
`mobilenetv4_bigru`, `mobilenetv4_mobilebert`.

- Requires the trained `CandidateSelection_best_<tag>.pth` checkpoint for the
  same model as the starting head (already in `Dataset/`).
- Builds a local crop cache (~15 GB full run) under `EIVG_FT_CACHE` (default
  `Dataset/ft_cache`, or `/content/ft_cache` on Colab). Keep that folder on
  fast local disk, not a network drive.
- Outputs: `Dataset/FT_best_<model>.pth`, `FT_results_<model>.csv`,
  `FT_history_<model>.csv`, `FT_probs_<model>.npz` (quick mode only writes the
  `*_quick.csv` history/results, no checkpoint/probs).
- `--allow-cpu` exists but is not practical.

### 6.5 Colab note for Pipeline A

In Colab, clone the repo (or copy the files), `pip install -r requirements.txt`,
put/download the dataset (e.g. `/content/InstanceVG Dataset` or mount Drive),
then edit `.env`/export `EIVG_DATASET_DIR` and `EIVG_IMAGE_DIR` (and
`EIVG_FT_CACHE=/content/ft_cache` for fine-tuning) and use the same
`python scripts/run_refcoco.py ...` commands. Set `HF_TOKEN` via
`google.colab.userdata` or `hf auth login`; never paste tokens into committed files.

### 6.6 Training completion status (audited 2026-12-31)

The committed `Dataset/` artifacts were copied from the original Drive runs; no
training was executed on the local Windows machine (it is CPU-only, `torch
2.14.1+cpu`, no CUDA). Full runs use all deduplicated train rows minus the 8%
dev image holdout (111,052 training samples). Remaining runs need a GPU (e.g.
Colab T4) and run through `scripts/run_refcoco.py` from the repo root.

**Complete (full results/history/val predictions + checkpoint committed):**

| Run | Result tag | val / testA / testB acc (%) |
| --- | --- | --- |
| `mobilenetv4_mobilebert` | `mobilenetv4__uncased__cat1` | 77.80 / 77.57 / 78.25 |
| `mobilenetv4_mobilebert --no-category` | `mobilenetv4__uncased__cat0` | 76.34 / 75.53 / 77.90 |
| `mobilenetv4_bigru` | `mobilenetv4__BiGRU__cat1` | 78.33 / 78.03 / 79.37 |
| `resnet18_bigru` | `resnet18__BiGRU__cat1` | 79.78 / 78.89 / 81.96 |
| `efficientnet_distilbert` | `efficientnet__uncased__cat1` | 79.16 / 78.06 / 80.73 |
| `efficientnet_bigru` | `efficientnet__BiGRU__cat1` | 80.28 / 77.96 / 81.79 |
| Fine-tune `resnet18_bigru` | `FT_results_resnet18_bigru.csv` | 81.22 / 81.21 / 83.22 |
| Fine-tune `efficientnet_distilbert` | `FT_results_efficientnet_distilbert.csv` | 82.36 / 81.60 / 82.51 |
| Ensemble of the 4 above | `Ensemble_results.csv` | top-3 82.68 val; all-4 82.76 val |

**Incomplete / missing (NOT done — finish these):**

| Run | What exists | Missing | Command to finish |
| --- | --- | --- | --- |
| `yolo26n_bigru` (full) | `_quick` results/history/val predictions (500 samples) and `CandidateSelection_best_yolo26n__BiGRU__cat1.pth` from a partial run (epoch 2) | full `results`, `history`, `val_predictions` CSVs (and full checkpoint) | `python scripts/run_refcoco.py RefCOCO_Run_YOLO26n.py` |
| `mobilevit_tinybert` | nothing | checkpoint, results, history, val predictions | `python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model mobilevit_tinybert` |
| Fine-tune `mobilenetv4_bigru` | `FT_best_mobilenetv4_bigru.pth` only (epoch 1, dev 82.53; run appears interrupted) | `FT_results_*.csv`, `FT_history_*.csv`, `FT_probs_*.npz` | `python scripts/run_refcoco.py RefCOCO_FineTune_Backbone.py --model mobilenetv4_bigru` |
| Fine-tune `mobilenetv4_mobilebert` | nothing | all `FT_*` artifacts | `python scripts/run_refcoco.py RefCOCO_FineTune_Backbone.py --model mobilenetv4_mobilebert` |

Also note: the full **`InstanceVG/`** pipeline (Pipeline B, section 7) has no
committed full runs yet — only local preprocessing/smoke outputs
(`results/candidate*`) exist on the original Windows machine; run sections 7.3
and 7.4 on a GPU to produce them.

### 6.7 Accuracy without YOLO (measured 2027-01-02)

All rows use ground-truth candidate boxes. Mixing weights are chosen on val only.
Test A+B is the pooled accuracy over 10,752 expressions.

| Model | val | testA | testB | Test A+B | Total parameters |
| --- | --- | --- | --- | --- | --- |
| Language + box geometry + category, **no image** | 78.77 | 76.15 | 81.73 | 78.79 | 3.8 M |
| ResNet-18 + BiGRU, fine-tuned | 81.22 | 81.21 | 83.22 | 82.16 | 15.3 M |
| ResNet-18 + BiGRU, fine-tuned, fused with the no-image model | 82.92 | 82.22 | 84.65 | 83.37 | 19.1 M |
| ResNet-18 + EfficientNet-B0/DistilBERT, both fine-tuned, fused | 84.30 | 83.86 | 85.20 | 84.50 | 88.1 M |
| All three fused | 85.20 | 84.18 | 85.53 | 84.82 | 92.0 M |
| All three, scores combined by random forest | 84.95* | 84.43 | 85.55 | 84.96 | 92.0 M + trees |
| All three, scores combined by XGBoost | 85.07* | 84.32 | 85.95 | **85.09** | 92.0 M + trees |

\* cross-validated inside val, because the trees are fitted on val.

- The model that never sees the image is within about 3.4 points of the fine-tuned
  ResNet-18. Box positions and category labels carry most of this protocol, so swapping
  the image backbone alone can only add a few points.
- Epochs: in the saved logs, 7 of the 8 full runs reach within 0.3 points of their best
  dev accuracy by epoch 6 (EfficientNet-B0 + BiGRU needs 15). `RefCOCO_Improved.py`
  therefore trains for at most 10 epochs, with patience 3.
- 95% intervals over images are in `Dataset/Fusion_results.csv` and `Dataset/Tree_results_stack.csv`.
  They overlap for the last three rows, so XGBoost is at best a small gain over fixed weights.

```bash
python scripts/run_refcoco.py RefCOCO_Improved.py --vision none       # CPU is enough, about 30 min
python scripts/run_refcoco.py RefCOCO_Fusion.py                       # seconds
python scripts/run_refcoco.py RefCOCO_Tree_Models.py stack            # XGBoost / random forest on the scores
python scripts/run_refcoco.py RefCOCO_Tree_Models.py train --vision yolo26n   # YOLO26n + XGBoost / random forest
# next, on a GPU: a phone-sized image network pretrained on image-text pairs (not run yet)
python scripts/run_refcoco.py RefCOCO_Improved.py --vision mobileclip2_s0
```

High-accuracy reference (not run yet, needs a GPU such as Colab T4; `notebooks/InstanceVG_Qwen_Colab.ipynb`
runs all of it in Colab). Qwen2.5-VL marks a
box, the closest candidate is chosen, and the result is fused with the small models:

```bash
pip install -U transformers accelerate
python scripts/download_eval_images.py --output /content/train2014
export EIVG_IMAGE_DIR=/content/train2014
python scripts/run_refcoco.py RefCOCO_VLM_Snap.py --limit 40          # smoke test
python scripts/run_refcoco.py RefCOCO_VLM_Snap.py                     # resumes if interrupted
python scripts/run_refcoco.py RefCOCO_Fusion.py --out Fusion_results_vlm.csv --members \
    FT_probs_resnet18_bigru.npz FT_probs_efficientnet_distilbert.npz VLM_probs_Qwen2_5_VL_3B_Instruct.npz
```

It has billions of parameters and may have seen COCO images or RefCOCO sentences in
pretraining. Report it as a reference, not as the mobile model.

---

## 7. Pipeline B — `InstanceVG/` project (hybrid + candidate experiments)

`InstanceVG/` is a separate, self-contained runner with its own dependencies.
It expects `InstanceVG/data/processed/refcoco_records.json` and
`InstanceVG/data/annotations/instances.json` (create them with
`python scripts/bootstrap_dataset.py` from the repo root) and accepts the image
folder via `--images`.

### 7.1 Install

Windows PowerShell:

```powershell
cd InstanceVG
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-hybrid.txt
```

Colab/Linux (keeps runtime CUDA torch):

```bash
cd InstanceVG
pip install -r requirements-colab.txt
```

Optional: copy `..\scripts\yolo26n.pt` into `InstanceVG\` (or pass
`--weights ..\scripts\yolo26n.pt`) to avoid Ultralytics downloading its own
weights. The local `models/` checkpoints (~700 MB) are not in the repo; all
models here start from public pretrained weights (timm/transformers/ultralytics).

### 7.2 Validate and smoke test

```powershell
$IMG = "C:\path\to\train2014"   # e.g. ..\..\"InstanceVG Dataset"\train2014-001\train2014
python -m src.hybrid.candidate_run preprocess --images $IMG
python -m src.hybrid.candidate_run smoke --images $IMG --workers 0 --output results\candidate_smoke
python -m src.hybrid.run validate --images $IMG
python -m src.hybrid.run smoke --images $IMG
```

`smoke` is a functional check only (1 epoch, tiny subsets), never a benchmark.

### 7.3 Full candidate-selection runs (ten configs: 5 architectures x no-PCA/PCA)

```powershell
python -m src.hybrid.candidate_run all --images $IMG --seeds 42 --variance 0.95 --workers 0
python -m src.hybrid.candidate_run all --images $IMG --seeds 42 123 2026 --variance 0.95 --workers 0
python -m src.hybrid.candidate_run compare --output results\candidate
```

Architectures: `resnet18_bigru`, `efficientnet_b0_distilbert`,
`mobilenetv4_bigru`, `yolo26_bigru`, `efficientnet_b0_bigru`.
Single configuration example:

```powershell
python -m src.hybrid.candidate_run train --algorithm resnet18_bigru --pca --variance 0.95 --images $IMG
```

Inference on testA with a saved checkpoint:

```powershell
python -m src.hybrid.candidate_run infer --split testA --images $IMG --checkpoint results\candidate\resnet18_bigru_nopca_seed42\best.pt
```

Outputs: `results/candidate/<run>/best.pt`, `latest.pt`, `training_history.csv`,
`result_rows.json`, `pca.joblib` (PCA runs), category reports; comparison
tables/workbook/plots under `results/candidate/` (`performance_results.xlsx`,
CSV, PNG/PDF). Runs reuse completed `result_rows.json` and resume from `latest.pt`.

### 7.4 Direct-box hybrid runs (separate task/output folder)

```powershell
python -m src.hybrid.run train --backbone efficientnet_b0 --images $IMG
python -m src.hybrid.run train --backbone yolo26 --pca --images $IMG
python -m src.hybrid.run all --images $IMG --seeds 42 123 2026
python -m src.hybrid.run infer --images $IMG --checkpoint results\hybrid\efficientnet_b0_pca95_seed42\best.pt
```

Outputs under `results/hybrid/`. Do not mix direct-box IoU numbers with
candidate-selection accuracy as if they were the same task.

### 7.5 Automation scripts

Windows (checks environment, preprocesses, smoke-tests, runs all candidate
configs and comparison; pass `-ImageDir` so it doesn't rely on the repo-parent
default):

```powershell
cd InstanceVG
.\run_all_experiments.ps1 -ImageDir $IMG
.\run_all_experiments.ps1 -ImageDir $IMG -Seeds 42,123,2026 -SkipSmoke
```

Linux/Colab (`configs/colab_experiments.json`; image folder defaults to
`/content/InstanceVG_data/train2014`, override with `INSTANCEVG_IMAGE_DIR`);
the script installs `requirements-colab.txt` and refuses to run without CUDA:

```bash
cd InstanceVG
INSTANCEVG_IMAGE_DIR="$IMG" bash run_colab_experiments.sh
```

The script writes `logs/`, `results/candidate*`, and reuses completed runs.

### 7.6 Legacy scripts

`InstanceVG/src/*.py` outside `src/hybrid/` (v2/v3/ONNX/quantization/
visualization/training) are included as source reference. They depend on
older checkpoints/data (`models/`, `results/`, `data/`) that are not in this
repo because of size; the public, self-contained workflows are the
`src.hybrid.*` commands above.

---

## 8. Verification checklist for a new AI/agent

1. `git clone` and `git status` — repo is clean at the latest `main`.
2. `pip install -r requirements.txt` succeeded.
3. `python scripts/bootstrap_dataset.py` prepared `Dataset/instances.json`,
   `Dataset/refcoco_records.json`, and `InstanceVG/data/...`.
4. COCO images found (or `scripts/download_images.py` run); verify image count
   is 82,783: `python -c "from pathlib import Path; print(len(list(Path(r'PATH').glob('*.jpg'))))"`.
5. `python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model resnet18_bigru --quick`
   runs end to end and prints results.
6. For ensemble: `python scripts/download_from_drive.py --list` shows all 9 files present, then run `RefCOCO_Ensemble.py`.
7. In `InstanceVG/`: install requirements, run `candidate_run preprocess` and `smoke` (and `run validate`).
8. Do not stage `.env`, tokens, generated `InstanceVG/data|results|models|logs`, or `Dataset/ft_cache`.

---

## 9. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `FileNotFoundError: instances.json not found under DATASET_DIR` | Run `python scripts/bootstrap_dataset.py` (decompresses `refcoco/instances.json.gz` into `Dataset/instances.json`). Check `EIVG_DATASET_DIR`. |
| `COCO train2014 images not found` / `No usable train/val rows` | Download images with `python scripts/download_images.py --output "InstanceVG Dataset"` or pass/export `EIVG_IMAGE_DIR` / `--images`. The wrapper auto-detects `Dataset/train2014`, `train2014-001/train2014`, and sibling `InstanceVG Dataset` layouts. |
| Original script points at `C:\Users\pc\OneDrive\...` | Don't run `RefCOCO_*.py` directly; use `python scripts/run_refcoco.py <script> ...` or set `EIVG_DATASET_DIR`/`EIVG_IMAGE_DIR`. |
| `RefCOCO_Ensemble.py` fails loading feature cache / tries `unused` image | Download missing full caches from Drive: `python scripts/download_from_drive.py` (needs the 4 full candidate caches + full text caches + checkpoints in `Dataset/`). |
| First full training seems stuck before epoch 1 | It is extracting and caching crop/text features once (can be long). Do not interrupt; subsequent runs reuse the cache. Or download the cache from Drive. |
| CUDA out of memory | Close other GPU jobs. For `InstanceVG`, lower `--batch-size`, keep `--workers 0`, use feature cache (default) or `--no-feature-cache` is not better for memory. For `RefCOCO_FineTune_Backbone.py`, reduce `--imgs-per-step`. |
| Fine-tune says `No GPU found` | Run on a CUDA GPU (e.g. Colab T4); CPU requires explicit `--allow-cpu` and is very slow. |
| Fine-tune crop cache fills disk | Point `EIVG_FT_CACHE` to a large local disk (e.g. `/content/ft_cache` on Colab); do not put it on Google Drive sync. |
| `psutil` error from `run_all_experiments.ps1` | `InstanceVG/requirements-hybrid.txt` now includes `psutil`; reinstall it or `pip install psutil`. |
| `gdown`/HF module missing | `pip install -r requirements.txt` (root); for InstanceVG use its requirements. |
| HF 401/403 on public image download | Public repo should work anonymously; check `--hf-repo deekshith09/InstanceVG-COCO`, clear a bad `HF_TOKEN`. For uploads run `hf auth login` or set a valid local `HF_TOKEN` (never commit it). |
| Git push rejected: file larger than 100 MB | Do not add >100 MB files to git; add them to Drive/HF and update `scripts/download_from_drive.py`/docs. `Dataset/instances.json`, large caches, `InstanceVG/data|models|results|logs` are git-ignored. |
| `yolo26n` weights not found / odd downloads | Run via wrapper (it runs from `scripts/` where `yolo26n.pt` lives) or copy `scripts/yolo26n.pt` to `InstanceVG/yolo26n.pt`. |
| Windows says `git status` shows case conflicts | The repo has only lowercase `scripts/`; Drive's `Scripts/` was merged into it. Don't create a separate `Scripts/` on Windows. |

---

## 10. Known limits / open items

- The 9 oversized files (>100 MB) are hosted on Hugging Face under `Dataset/` and can be downloaded with `python scripts/download_oversized.py` (or from the public Drive folder with `--source drive`); caches/instances can also be regenerated locally.
- Training is only partially complete: the full `yolo26n_bigru`, `mobilevit_tinybert`,
  fine-tune `mobilenetv4_bigru`, fine-tune `mobilenetv4_mobilebert`, and the
  `InstanceVG/` pipeline runs still need to be trained on a GPU (see section 6.6).
- `Dataset/` contains results from the original runs; exact numeric reproduction depends on GPU, library versions and nondeterministic kernels. Use `InstanceVG/requirements-hybrid.txt` for the pinned local hybrid environment.
- `InstanceVG/models/` checkpoints, `InstanceVG/data/`, `InstanceVG/results/` and the old `Instance VG` experiments were not committed per scope (code/configs/docs only).
- The `RefCOCO_*.py` scripts were intentionally left unmodified; `scripts/run_refcoco.py` is the supported way to run them with repo-relative `.env`/paths.
- The Drive folder and Hugging Face dataset are external resources; if either becomes private, update `.env`/auth or re-upload from the local dataset.
