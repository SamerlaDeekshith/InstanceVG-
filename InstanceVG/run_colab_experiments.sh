#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
CONFIG="${INSTANCEVG_CONFIG:-configs/colab_experiments.json}"
IMAGE_DIR="${INSTANCEVG_IMAGE_DIR:-/content/InstanceVG_data/train2014}"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/colab_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "Project: $PROJECT_DIR"
echo "Images:  $IMAGE_DIR"
echo "Config:  $CONFIG"

test -f data/processed/refcoco_records.json || { echo 'Prepared RefCOCO records missing.'; exit 1; }
test -f data/annotations/instances.json || { echo 'COCO instances annotations missing.'; exit 1; }
test -d "$IMAGE_DIR" || { echo "COCO image directory missing: $IMAGE_DIR"; exit 1; }

python -m pip install -r requirements-colab.txt
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Select a GPU runtime (Tesla T4) in Colab and rerun.")
print("PyTorch", torch.__version__)
print("CUDA", torch.version.cuda)
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
PY

readarray -t SETTINGS < <(python - "$CONFIG" <<'PY'
import json, sys
cfg=json.load(open(sys.argv[1], encoding="utf-8"))
print(cfg["epochs"])
print(cfg["batch_size"])
print(cfg["learning_rate"])
print(cfg["early_stopping_patience"])
print(cfg["pca_retained_variance"])
print(" ".join(map(str,cfg["seeds"])))
print(cfg["output"])
PY
)
EPOCHS="${SETTINGS[0]}"
BATCH_SIZE="${SETTINGS[1]}"
LEARNING_RATE="${SETTINGS[2]}"
PATIENCE="${SETTINGS[3]}"
PCA_VARIANCE="${SETTINGS[4]}"
SEEDS=( ${SETTINGS[5]} )
OUTPUT="${SETTINGS[6]}"

python -m src.hybrid.candidate_run preprocess --images "$IMAGE_DIR" --records data/processed/refcoco_records.json --instances data/annotations/instances.json
python -m src.hybrid.candidate_run smoke --images "$IMAGE_DIR" --records data/processed/refcoco_records.json --instances data/annotations/instances.json --workers 2 --output results/candidate_smoke
python -m src.hybrid.candidate_run all --images "$IMAGE_DIR" --records data/processed/refcoco_records.json --instances data/annotations/instances.json --workers 2 --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --lr "$LEARNING_RATE" --patience "$PATIENCE" --variance "$PCA_VARIANCE" --seeds "${SEEDS[@]}" --output "$OUTPUT"
python -m src.hybrid.candidate_run compare --output "$OUTPUT"
echo "Completed candidate experiments and comparison. Log: $LOG_FILE"
