
import statistics
import numpy as np
import onnxruntime as ort
import torch

from torch.utils.data import DataLoader, Subset
from src.dataset_loader import RefCOCODataset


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

    intersection = (
        max(0, ix2 - ix1) * max(0, iy2 - iy1)
    )

    pred_area = max(0, px2 - px1) * max(0, py2 - py1)
    target_area = max(0, tx2 - tx1) * max(0, ty2 - ty1)

    union = pred_area + target_area - intersection

    return intersection / (union + 1e-7)


def main():

    print("Loading validation dataset...")

    dataset = RefCOCODataset(split="val")

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:100].tolist()

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False
    )

    print("Loading ONNX INT8 model...")

    session = ort.InferenceSession(
        "models/instancevg_v3_int8.onnx",
        providers=["CPUExecutionProvider"]
    )

    all_ious = []

    print("Evaluating 100 images...")

    for index, batch in enumerate(loader):

        outputs = session.run(
            None,
            {
                "images": batch["image"].numpy(),
                "input_ids": batch["input_ids"].numpy(),
                "attention_mask": batch["attention_mask"].numpy()
            }
        )

        pred = outputs[0][0]
        target = batch["bbox"].numpy()[0]

        iou = calculate_iou(pred, target)
        all_ious.append(iou)

        print(
            f"Image {index + 1:03d}: "
            f"IoU = {iou:.4f}"
        )

    mean_iou = statistics.mean(all_ious)

    success = sum(
        value >= 0.5 for value in all_ious
    ) / len(all_ious) * 100

    print("\n========== ONNX INT8 EVALUATION ==========")
    print("Images tested:", len(all_ious))
    print("Mean IoU:", round(mean_iou, 4))
    print("Success @ IoU 0.5:", round(success, 2), "%")


if __name__ == "__main__":
    main()
