# InstanceVG Dataset (RefCOCO / COCO train2014)

Annotations and referring-expression records for the InstanceVG project. The
82,783 COCO train2014 images (~13.7 GB) are hosted on Hugging Face at
[`deekshith09/InstanceVG-COCO`](https://huggingface.co/datasets/deekshith09/InstanceVG-COCO)
because GitHub limits repositories to 5 GB and files to 100 MB. On Hugging Face
the JPGs are split into `train2014-001/train2014/part_*/` subfolders of at most
9,500 files (HF allows 10,000 files per directory); `download_images.py` flattens
them back into the local layout below.

## Start here (setup & AI handoff)

- **[`AI_HANDOFF.md`](AI_HANDOFF.md)** — complete setup, data, environment,
  token, cross-link and run instructions (written so another AI agent or a new
  contributor can bootstrap the repo from scratch).
- **Quick setup:** `pip install -r requirements.txt` then
  `python scripts/bootstrap_dataset.py` (see [`.env.example`](.env.example)).
- **External resources:** GitHub repository is this repo; COCO images and
  annotations are on Hugging Face at
  [`deekshith09/InstanceVG-COCO`](https://huggingface.co/datasets/deekshith09/InstanceVG-COCO);
  the original Drive folder (source of the training scripts/results/checkpoints)
  is [here](https://drive.google.com/drive/folders/1xXR3vxuU6xmUpgmqYInC2yvBymfBbJEi?usp=sharing).
- **Accuracy without YOLO:** fused models reach 85.09% on Test A+B; results, commands and
  the shorter training recipe are in section 6.7 of [`AI_HANDOFF.md`](AI_HANDOFF.md).
- **Second codebase:** the `InstanceVG/` folder contains the `Instance VG`
  spatial-BiGRU / candidate-selection experiment runner (code, configs, docs);
  see [`InstanceVG/README.md`](InstanceVG/README.md) and `AI_HANDOFF.md` for
  its commands.

## Contents of this repository

| File | Description | Size |
| --- | --- | --- |
| `refcoco_records.json` | 142,210 referring-expression records (`image_id`, `image_file`, `annotation_id`, `expression`, `bbox`, `category_id`, `split`) | 29.6 MB |
| `refcoco/instances.json.gz` | Gzipped COCO-format instances: 19,994 images, 196,771 annotations, 80 categories (decompresses to 120 MB `instances.json`) | 37.4 MB |
| `refcoco/refs(unc).p` | 50,000 RefCOCO UNC refs | 31.7 MB |
| `refcoco/refs(google).p` | 50,000 RefCOCO Google refs | 31.8 MB |
| `scripts/upload_images_to_hf.py` | One-time upload of the local image folder to Hugging Face | — |
| `scripts/download_images.py` | Download images + annotations and rebuild the original folder layout | — |
| `scripts/RefCOCO_*.py` | Candidate-selection, hybrid-model, fine-tuning, YOLO26n and ensemble training/evaluation scripts | — |
| `scripts/run_refcoco.py` | Wrapper that loads `.env`, auto-detects paths and runs any `RefCOCO_*.py` script | — |
| `scripts/bootstrap_dataset.py` | Prepares `Dataset/` and `InstanceVG/data/` files; optional HF/Drive downloads | — |
| `scripts/download_oversized.py` | Downloads the 9 oversized files omitted from GitHub (feature caches + `instances.json`) from Hugging Face (`--source drive` for the Drive mirror) | — |
| `scripts/download_from_drive.py` | Downloads the same 9 oversized files from Drive (fallback used by `download_oversized.py --source drive`) | — |
| `scripts/yolo26n.pt` | YOLO26n COCO-pretrained weights used by `RefCOCO_Run_YOLO26n.py` | 5.5 MB |
| `InstanceVG/` | Code, configs, requirements and docs of the `Instance VG` project (candidate-selection + direct-box hybrid runners) | — |
| `requirements.txt`, `.env.example` | Root dependencies for the RefCOCO scripts/helpers and template environment file | — |
| `Dataset/CandidateSelection_best_*.pth` | Trained candidate-selection checkpoints (ResNet-18, EfficientNet-B0, MobileNetV4, YOLO26n variants) | — |
| `Dataset/FT_best_*.pth` | Fine-tuned backbone checkpoints | — |
| `Dataset/*.csv`, `Dataset/*.npz` | Training histories, metrics, validation predictions and ensemble results | — |
| `Dataset/feature_cache/` | Cached candidate/text features (small/quick caches included; oversized caches are regenerated) | — |

### Notes on the training data in `Dataset/`

- `Dataset/instances.json` (120 MB) is not committed because it exceeds GitHub's
  100 MB file limit; it is byte-identical to the gzipped
  `refcoco/instances.json.gz`. Decompress it with:
  `python -c "import gzip,shutil; shutil.copyfileobj(gzip.open('refcoco/instances.json.gz','rb'), open('Dataset/instances.json','wb'))"`
- Eight large `Dataset/feature_cache/*.pt` files (114 MB–1.9 GB each) are also
  omitted from GitHub for the same reason. They are hosted on Hugging Face under
  `Dataset/` (Drive mirror available) and can be restored with
  `python scripts/download_oversized.py`; they are also regenerated
  automatically on the first run of the corresponding training script. The
  smaller cache files are included in this repo.
- **Training status:** full candidate-selection results/checkpoints are committed
  for the MobileNetV4, ResNet-18, EfficientNet-B0 models and two fine-tunes, plus
  ensemble results. Still pending on GPU: full `yolo26n_bigru`,
  `mobilevit_tinybert`, fine-tune `mobilenetv4_bigru` and
  `mobilenetv4_mobilebert`, and the `InstanceVG/` pipeline runs — see section 6.6
  of [`AI_HANDOFF.md`](AI_HANDOFF.md).
- `Dataset/refcoco_records.json` is identical to `refcoco_records.json` in the
  repo root.
- The original `RefCOCO_*.py` scripts hard-code a local Windows dataset path.
  Use `python scripts/run_refcoco.py <Script>.py ...` (which reads `.env`,
  defaults `EIVG_DATASET_DIR` to `Dataset/` and auto-detects the images), or set
  `EIVG_DATASET_DIR` and `EIVG_IMAGE_DIR` yourself, e.g.
  `set EIVG_DATASET_DIR=%CD%\Dataset`.
- Run `python scripts/bootstrap_dataset.py` to create `Dataset/instances.json`,
  prepare `InstanceVG/data/`, and check the image path. See
  [`AI_HANDOFF.md`](AI_HANDOFF.md) for the full guide.

RefCOCO official splits in `refcoco_records.json`: `train` 120,624,
`val` 10,834, `testA` 5,657, `testB` 5,095, covering 19,994 unique images.

## Rebuild the full local dataset

```powershell
pip install huggingface_hub
python scripts/download_images.py
```

By default this creates `../InstanceVG Dataset` with:

```
InstanceVG Dataset/
  refcoco_records.json
  refcoco/
    instances.json
    refs(unc).p
    refs(google).p
  train2014-001/train2014/COCO_train2014_*.jpg
```

Override the destination with `--output PATH` and the HF repo with `--hf-repo ID`.
The `Instance VG` project expects `--images ..\train2014-001\train2014` from its own
directory, which matches this layout.

## Upload the images to Hugging Face (one time, from the machine holding the JPGs)

```powershell
pip install huggingface_hub
hf auth login   # or set HF_TOKEN
python scripts/upload_images_to_hf.py --dataset-dir "C:\Users\deeks\OneDrive\Pictures\MAJOR PROJECT\InstanceVG Dataset"
```

The upload commits files in batches of 500 and skips files already in the HF
repo, so it is resumable. Add `--private` to make the HF dataset private,
`--dry-run` to preview, or `--hf-repo USER/NAME` to use a different repo.

## Licensing

COCO images retain their original Flickr licenses (see the `licenses` array in
`instances.json`); COCO annotations are CC BY 4.0. RefCOCO expressions follow
the original RefCOCO/ReferItGame terms. See https://cocodataset.org/#termsofuse.
