# InstanceVG spatial BiGRU experiments

> **Repository note:** this folder contains the code, configs and docs copied from
> the local `Instance VG` project. Generated folders (`data/`, `results/`,
> `models/`, `logs/`, `.venv/`) and the 5.5 MB `yolo26n.pt` (available at
> `../scripts/yolo26n.pt`) are not committed here. Run
> `python scripts/bootstrap_dataset.py` from the repository root to create the
> `data/` files, then follow the repository-level
> [`AI_HANDOFF.md`](../AI_HANDOFF.md) for full setup commands, paths, links to
> Hugging Face/Drive and running instructions. On Windows, copy
> `..\scripts\yolo26n.pt` into this folder or pass `--weights` if you want to
> avoid Ultralytics downloading its own copy.

The earlier direct-box-regression experiment runner remains available for YOLO26 + BiGRU and EfficientNet-B0 + BiGRU. The candidate-based runner below implements the five architectures and ten configurations requested for the paper comparison. These are separate tasks and result directories: candidate selection writes under `results/candidate`, while direct-box regression writes under `results/hybrid`.

## Dataset

The prepared records are `data/processed/refcoco_records.json`, and the bundled annotations are `data/annotations/instances.json`. The default image path is `/content/InstanceVG_data/train2014`; override it with `--images` when needed. The supplied COCO image folder has 82,783 files; validation found all referenced image files readable, no image IDs crossing splits, and 8,426 exact duplicate image/annotation/expression rows. The candidate dataset removes those duplicates in memory only, using all 133,784 remaining records by default. RefCOCO has the official `train`, `val`, `testA`, and `testB` partitions. Training uses color jitter only; validation and testing use deterministic resize and ImageNet normalization.

## PowerShell setup and commands

Run from the `Instance VG` directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Google Colab

Upload `InstanceVG_Colab.zip` in the Colab file pane (or use `google.colab.files.upload()`), then extract the project into `/content/InstanceVG`. The COCO images should already be at `/content/InstanceVG_data/train2014`. No Google Drive mount is used. The project defaults, `configs/colab_experiments.json`, and `run_colab_experiments.sh` are set to these paths. The Colab requirements file preserves the runtime's CUDA-enabled PyTorch and installs only additional dependencies.

```python
from google.colab import files
files.upload()  # choose InstanceVG_Colab.zip
```

```bash
unzip -q InstanceVG_Colab.zip -d /content
cd /content/InstanceVG
bash run_colab_experiments.sh
```

The script verifies CUDA, validates annotations and image readability, runs all ten smoke configurations, trains the five architectures with and without 95% PCA on the full deduplicated dataset, and generates comparison tables and plots. It saves progress logs under `logs/` and reuses completed run records and epoch checkpoints. Edit the JSON config for seeds, epochs, batch size, and output path; the default seed is 42.

YOLO26 uses Ultralytics' actual `yolo26n.pt` pretrained checkpoint. Its first use downloads the official weights. It raises an explicit error if the installed Ultralytics model does not expose the expected neck feature input. EfficientNet uses timm's pretrained `efficientnet_b0.ra_in1k` weights. Both visual backbones are frozen in the PCA and no-PCA comparisons; the text encoder and grounding layers are trainable.

```powershell
# Dataset structure, annotation, missing/corrupt image and split checks
python -m src.hybrid.run validate --images ..\train2014-001\train2014

# Run all four configurations on two samples for one epoch
python -m src.hybrid.run smoke --images ..\train2014-001\train2014

# Four individual full experiments (three seeds by default)
python -m src.hybrid.run train --backbone yolo26 --images ..\train2014-001\train2014
python -m src.hybrid.run train --backbone yolo26 --pca --images ..\train2014-001\train2014
python -m src.hybrid.run train --backbone efficientnet_b0 --images ..\train2014-001\train2014
python -m src.hybrid.run train --backbone efficientnet_b0 --pca --images ..\train2014-001\train2014

# Build preprocessing validation, feature summaries, and visualizations
python -m src.hybrid.candidate_run preprocess --images ..\train2014-001\train2014

# Smoke test all ten candidate-selection configurations (one seed, tiny subsets)
python -m src.hybrid.candidate_run smoke --images ..\train2014-001\train2014

# Run all ten candidate-based experiments, one seed initially
python -m src.hybrid.candidate_run all --images ..\train2014-001\train2014 --seeds 42 --variance 0.95

# Reproduce with three seeds or run optional PCA variance thresholds
python -m src.hybrid.candidate_run all --images ..\train2014-001\train2014 --seeds 42 123 2026 --variance 0.95
python -m src.hybrid.candidate_run all --images ..\train2014-001\train2014 --seeds 42 --variance 0.90
python -m src.hybrid.candidate_run all --images ..\train2014-001\train2014 --seeds 42 --variance 0.99

# Build candidate Excel/CSV comparisons and PNG/PDF metric plots
python -m src.hybrid.candidate_run compare --output results\candidate

# Inference on the official testA split using a saved best checkpoint
python -m src.hybrid.run infer --images ..\train2014-001\train2014 --checkpoint results\hybrid\efficientnet_b0_pca95_seed42\best.pt

# Candidate-selection inference
python -m src.hybrid.candidate_run infer --split testA --checkpoint results\candidate\resnet18_bigru_nopca_seed42\best.pt

# PowerShell automation: environment check, preprocessing, smoke, full run and comparison
.\run_all_experiments.ps1
# Optional multi-seed run (completed seed 42 results are reused)
.\run_all_experiments.ps1 -Seeds 42,123,2026
# Skip smoke if all ten smoke configurations already passed
.\run_all_experiments.ps1 -SkipSmoke
```

Useful overrides include `--records`, `--instances`, `--images`, `--output`, `--weights`, `--batch-size`, `--epochs`, `--lr`, `--workers`, `--train-limit`, `--val-limit`, `--test-limit`, and `--resume` (continue from that run's `latest.pt`). If `--weights` is omitted, YOLO26 selects `yolo26n.pt`; timm backbones select their configured pretrained weights. Use `--weights PATH` for a compatible local backbone checkpoint.

## Outputs and metrics

Each candidate run stores `best.pt`, `latest.pt`, per-epoch history, and (for PCA) `pca.joblib` plus measured feature dimensions, retained variance, fit time, and a training-token memory estimate. Results include candidate selection accuracy, mean IoU and grounding success at IoU 0.5 and 0.75, training and inference time, parameter counts, checkpoint size, and category-level diagnostics. The comparison utility writes `performance_results.xlsx`, comparison CSV tables, and PNG/PDF figures. Candidate micro precision, recall and F1 are also recorded; for one-choice multiclass selection, each equals candidate accuracy. `smoke` is a functional check, not a performance benchmark. Full multi-seed scores remain pending until the corresponding runs finish.

## Method limits

PCA uses a capped sample of up to 120,000 training spatial tokens and IncrementalPCA above 100,000 tokens. PCA never sees validation or test features during fitting. It reduces channel dimension while preserving token order. YOLO26 results also depend on the exact installed Ultralytics version and downloaded weights.

## Candidate-based experiment protocol

The candidate runner uses the same per-image pool of COCO instance annotation boxes for all five architectures and both PCA settings. It scores candidates from local visual features and the expression representation, then returns one selected box. The true target annotation is present in the candidate pool, but its target index is used only as the training/evaluation label; the prediction method receives no target index. This is annotation-based candidate selection, not detector-generated proposals, and does not measure proposal recall. The supplied paper does not specify its candidate-generation method, so historical paper accuracy values are shown separately and should not be treated as a directly comparable reproduction without that missing protocol detail.
