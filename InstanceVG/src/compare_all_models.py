
import statistics
import torch
import onnxruntime as ort

from torch.utils.data import DataLoader, Subset

from src.dataset_loader import RefCOCODataset
from src.baseline_models import CNNLSTMModel, CNNTransformerModel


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


def calculate_metrics(ious):
    mean_iou = statistics.mean(ious)
    true_positive = sum(value >= 0.5 for value in ious)
    false_positive = len(ious) - true_positive
    false_negative = len(ious) - true_positive

    precision = true_positive / (true_positive + false_positive + 1e-7)
    recall = true_positive / (true_positive + false_negative + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)

    success = true_positive / len(ious) * 100

    return mean_iou, success, precision * 100, recall * 100, f1 * 100


def evaluate_torch(model, loader, name, device):
    model.eval()
    ious = []

    print("\nEvaluating", name)

    with torch.no_grad():
        for index, batch in enumerate(loader):

            images = batch["image"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)

            output = model(images, ids, mask)

            pred = output["bbox"][0].cpu().tolist()
            target = batch["bbox"][0].tolist()

            ious.append(calculate_iou(pred, target))

            if (index + 1) % 50 == 0:
                print(name, index + 1, "/500")

    return calculate_metrics(ious)


def evaluate_onnx(path, loader, name):
    session = ort.InferenceSession(
        path,
        providers=["CPUExecutionProvider"]
    )

    ious = []

    print("\nEvaluating", name)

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
        target = batch["bbox"][0].numpy()

        ious.append(calculate_iou(pred, target))

        if (index + 1) % 50 == 0:
            print(name, index + 1, "/500")

    return calculate_metrics(ious)


def print_result(name, metrics):
    mean_iou, success, precision, recall, f1 = metrics

    print("\n", name)
    print("Mean IoU:", round(mean_iou, 4))
    print("Localization Accuracy:", round(success, 2), "%")
    print("Precision:", round(precision, 2), "%")
    print("Recall:", round(recall, 2), "%")
    print("F1-score:", round(f1, 2), "%")


def main():
    device = torch.device("cpu")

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
        shuffle=False,
        num_workers=0
    )

    results = {}

    print("\nLoading CNN-LSTM...")
    cnn_lstm = CNNLSTMModel()
    checkpoint = torch.load(
        "models/cnn_lstm.pth",
        map_location=device,
        weights_only=False
    )
    cnn_lstm.load_state_dict(checkpoint["model_state_dict"])
    cnn_lstm.to(device)

    results["CNN-LSTM"] = evaluate_torch(
        cnn_lstm, loader, "CNN-LSTM", device
    )

    del cnn_lstm

    print("\nLoading CNN-Transformer...")
    cnn_transformer = CNNTransformerModel()
    checkpoint = torch.load(
        "models/cnn_transformer.pth",
        map_location=device,
        weights_only=False
    )
    cnn_transformer.load_state_dict(checkpoint["model_state_dict"])
    cnn_transformer.to(device)

    results["CNN-Transformer"] = evaluate_torch(
        cnn_transformer, loader, "CNN-Transformer", device
    )

    del cnn_transformer

    results["Proposed ONNX FP32"] = evaluate_onnx(
        "models/instancevg_v3.onnx",
        loader,
        "Proposed ONNX FP32"
    )

    results["Proposed ONNX INT8"] = evaluate_onnx(
        "models/instancevg_v3_int8.onnx",
        loader,
        "Proposed ONNX INT8"
    )

    print("\n========== FINAL 500-IMAGE COMPARISON ==========")
    print("Validation images:", 500)

    for name, metrics in results.items():
        print_result(name, metrics)

    print("\nNote:")
    print("Precision, recall and F1 use one predicted box")
    print("and one ground-truth box per image.")
    print("They are equivalent to the IoU >= 0.5 success rate")
    print("under this evaluation rule.")

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
