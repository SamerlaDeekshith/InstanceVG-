
import statistics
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

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    pred_area = max(0, px2 - px1) * max(0, py2 - py1)
    target_area = max(0, tx2 - tx1) * max(0, ty2 - ty1)

    union = pred_area + target_area - intersection

    return intersection / (union + 1e-7)


def evaluate_model(session, loader, model_name):
    all_ious = []

    print(f"\nEvaluating {model_name}...")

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

        if (index + 1) % 50 == 0:
            print(f"{model_name}: {index + 1}/500 images completed")

    mean_iou = statistics.mean(all_ious)

    success = (
        sum(value >= 0.5 for value in all_ious)
        / len(all_ious) * 100
    )

    return mean_iou, success


def main():

    print("Loading validation dataset...")

    dataset = RefCOCODataset(split="val")

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:500].tolist()

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False
    )

    print("Loading ONNX FP32 model...")

    fp32_session = ort.InferenceSession(
        "models/instancevg_v3.onnx",
        providers=["CPUExecutionProvider"]
    )

    print("Loading ONNX INT8 model...")

    int8_session = ort.InferenceSession(
        "models/instancevg_v3_int8.onnx",
        providers=["CPUExecutionProvider"]
    )

    fp32_iou, fp32_success = evaluate_model(
        fp32_session, loader, "ONNX FP32"
    )

    int8_iou, int8_success = evaluate_model(
        int8_session, loader, "ONNX INT8"
    )

    print("\n========== 500-IMAGE COMPARISON ==========")

    print("Images tested: 500")

    print("\nONNX FP32:")
    print("Mean IoU:", round(fp32_iou, 4))
    print("Success @ IoU 0.5:", round(fp32_success, 2), "%")

    print("\nONNX INT8:")
    print("Mean IoU:", round(int8_iou, 4))
    print("Success @ IoU 0.5:", round(int8_success, 2), "%")

    print("\nDifference (INT8 - FP32):")
    print("Mean IoU difference:", round(int8_iou - fp32_iou, 4))
    print(
        "Success rate difference:",
        round(int8_success - fp32_success, 2),
        "percentage points"
    )

    print("\n========== EVALUATION COMPLETED ==========")


if __name__ == "__main__":
    main()
