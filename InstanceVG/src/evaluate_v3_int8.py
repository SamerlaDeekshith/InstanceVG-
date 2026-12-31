
import json
import random
import torch
from torch.utils.data import DataLoader, Subset

from src.instancevg_model import InstanceVGModel
from src.dataset_loader import RefCOCODataset

torch.backends.quantized.engine = "onednn"

DEVICE = torch.device("cpu")
CHECKPOINT = "models/instancevg_v3_int8.pth"

# Reproducible validation subset
random.seed(42)
torch.manual_seed(42)

print("Loading validation dataset...")
dataset = RefCOCODataset(split="val")
indices = list(range(len(dataset)))
random.shuffle(indices)
indices = indices[:100]

subset = Subset(dataset, indices)
loader = DataLoader(subset, batch_size=1, shuffle=False)

print("Loading original model...")
model = InstanceVGModel().to(DEVICE)

# Apply dynamic quantization before loading INT8 weights
print("Preparing INT8 architecture...")
model = torch.ao.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

print("Loading INT8 checkpoint...")
state = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)
model.load_state_dict(state)
model.eval()

print("INT8 model loaded successfully.")

def calculate_iou(pred, target):
    px1 = pred[0] - pred[2] / 2
    py1 = pred[1] - pred[3] / 2
    px2 = pred[0] + pred[2] / 2
    py2 = pred[1] + pred[3] / 2

    tx1 = target[0] - target[2] / 2
    ty1 = target[1] - target[3] / 2
    tx2 = target[0] + target[2] / 2
    ty2 = target[1] + target[3] / 2

    ix1 = max(px1, tx1)
    iy1 = max(py1, ty1)
    ix2 = min(px2, tx2)
    iy2 = min(py2, ty2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    intersection = iw * ih

    area_p = max(0, px2 - px1) * max(0, py2 - py1)
    area_t = max(0, tx2 - tx1) * max(0, ty2 - ty1)

    union = area_p + area_t - intersection

    return intersection / (union + 1e-8)


ious = []

print("\nEvaluating 100 validation images...")

with torch.no_grad():
    for i, batch in enumerate(loader):
        images = batch["image"].to(DEVICE)
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        targets = batch["bbox"].to(DEVICE)

        output = model(images, input_ids, attention_mask)

        predictions = output["bbox"].squeeze(0).cpu().tolist()
        target = targets.squeeze(0).cpu().tolist()

        iou = calculate_iou(predictions, target)
        ious.append(iou)

        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/100 images")

mean_iou = sum(ious) / len(ious)
success = sum(x >= 0.5 for x in ious) / len(ious)

print("\n========== V3 INT8 EVALUATION ==========")
print("Images tested:", len(ious))
print(f"Mean IoU: {mean_iou:.4f}")
print(f"Success @ IoU 0.5: {success:.2%}")
