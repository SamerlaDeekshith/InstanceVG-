
import os
import sys
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset

from src.baseline_models import CNNLSTMModel, CNNTransformerModel
from src.dataset_loader import RefCOCODataset


def calculate_iou(pred, target):
    px1 = pred[:, 0] - pred[:, 2] / 2
    py1 = pred[:, 1] - pred[:, 3] / 2
    px2 = pred[:, 0] + pred[:, 2] / 2
    py2 = pred[:, 1] + pred[:, 3] / 2

    tx1 = target[:, 0] - target[:, 2] / 2
    ty1 = target[:, 1] - target[:, 3] / 2
    tx2 = target[:, 0] + target[:, 2] / 2
    ty2 = target[:, 1] + target[:, 3] / 2

    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)

    intersection = (
        (ix2 - ix1).clamp(min=0)
        * (iy2 - iy1).clamp(min=0)
    )

    pred_area = (
        (px2 - px1).clamp(min=0)
        * (py2 - py1).clamp(min=0)
    )

    target_area = (
        (tx2 - tx1).clamp(min=0)
        * (ty2 - ty1).clamp(min=0)
    )

    union = pred_area + target_area - intersection

    return intersection / (union + 1e-7)


def calculate_loss(pred, target):
    iou = calculate_iou(pred, target)
    loss = F.smooth_l1_loss(pred, target) + 0.5 * (1 - iou.mean())
    return loss, iou


def main():

    if len(sys.argv) != 2:
        print("Usage: python -m src.train_baseline cnn_lstm")
        print("   or: python -m src.train_baseline cnn_transformer")
        return

    model_name = sys.argv[1].lower()

    if model_name == "cnn_lstm":
        model = CNNLSTMModel()
        output_path = "models/cnn_lstm.pth"
    elif model_name == "cnn_transformer":
        model = CNNTransformerModel()
        output_path = "models/cnn_transformer.pth"
    else:
        print("Unknown model name.")
        return

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Model:", model_name)
    print("Device:", device)

    model = model.to(device)

    # Freeze the pretrained visual encoder
    for parameter in model.visual_encoder.parameters():
        parameter.requires_grad = False

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.0001
    )

    print("Loading datasets...")

    train_dataset = RefCOCODataset(split="train")
    val_dataset = RefCOCODataset(split="val")

    train_generator = torch.Generator().manual_seed(42)
    val_generator = torch.Generator().manual_seed(42)

    train_indices = torch.randperm(
        len(train_dataset),
        generator=train_generator
    )[:5000].tolist()

    val_indices = torch.randperm(
        len(val_dataset),
        generator=val_generator
    )[:500].tolist()

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=1,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    epochs = 5
    best_val_loss = float("inf")

    os.makedirs("models", exist_ok=True)

    for epoch in range(epochs):

        model.train()
        model.visual_encoder.eval()

        train_total = 0.0

        for index, batch in enumerate(train_loader):

            images = batch["image"].to(device)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            targets = batch["bbox"].to(device)

            optimizer.zero_grad()

            predictions = model(images, ids, mask)

            loss, _ = calculate_loss(
                predictions["bbox"], targets
            )

            loss.backward()
            optimizer.step()

            train_total += loss.item()

            if (index + 1) % 500 == 0:
                print(
                    f"Training: {index + 1}/5000"
                )

        model.eval()

        val_total = 0.0
        val_ious = []

        with torch.no_grad():

            for batch in val_loader:

                images = batch["image"].to(device)
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                targets = batch["bbox"].to(device)

                predictions = model(images, ids, mask)

                loss, iou = calculate_loss(
                    predictions["bbox"], targets
                )

                val_total += loss.item()
                val_ious.append(iou.item())

        avg_train = train_total / len(train_loader)
        avg_val = val_total / len(val_loader)
        mean_iou = sum(val_ious) / len(val_ious)

        success = sum(
            value >= 0.5 for value in val_ious
        ) / len(val_ious) * 100

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("Training loss:", round(avg_train, 6))
        print("Validation loss:", round(avg_val, 6))
        print("Mean IoU:", round(mean_iou, 4))
        print("Success @ IoU 0.5:", round(success, 2), "%")

        if avg_val < best_val_loss:
            best_val_loss = avg_val

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_loss": best_val_loss
                },
                output_path
            )

            print("Checkpoint saved:", output_path)

    print("\nTraining completed:", model_name)


if __name__ == "__main__":
    main()
