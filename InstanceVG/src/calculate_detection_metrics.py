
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


def evaluate(session, loader, model_name):
    tp = 0
    fp = 0
    fn = 0

    for batch in loader:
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

        if iou >= 0.5:
            tp += 1
        else:
            fp += 1
            fn += 1

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = tp / len(loader)

    print(f"\n{model_name} RESULTS")
    print("Images tested:", len(loader))
    print("Localization accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1-score:", round(f1 * 100, 2), "%")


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

    models = [
        ("ONNX FP32", "models/instancevg_v3.onnx"),
        ("ONNX INT8", "models/instancevg_v3_int8.onnx")
    ]

    for name, path in models:
        print("\nLoading", name)

        session = ort.InferenceSession(
            path,
            providers=["CPUExecutionProvider"]
        )

        evaluate(session, loader, name)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
