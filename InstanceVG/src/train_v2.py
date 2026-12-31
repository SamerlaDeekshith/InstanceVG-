import os
import torch
import torch.nn.functional as F

from src.instancevg_model import InstanceVGModel
from src.dataset_loader import create_dataloader


def calculate_iou(predicted, target):

    pred_x1 = predicted[:, 0] - predicted[:, 2] / 2
    pred_y1 = predicted[:, 1] - predicted[:, 3] / 2
    pred_x2 = predicted[:, 0] + predicted[:, 2] / 2
    pred_y2 = predicted[:, 1] + predicted[:, 3] / 2

    target_x1 = target[:, 0] - target[:, 2] / 2
    target_y1 = target[:, 1] - target[:, 3] / 2
    target_x2 = target[:, 0] + target[:, 2] / 2
    target_y2 = target[:, 1] + target[:, 3] / 2

    intersection_x1 = torch.maximum(pred_x1, target_x1)
    intersection_y1 = torch.maximum(pred_y1, target_y1)
    intersection_x2 = torch.minimum(pred_x2, target_x2)
    intersection_y2 = torch.minimum(pred_y2, target_y2)

    intersection = (
        (intersection_x2 - intersection_x1).clamp(min=0)
        *
        (intersection_y2 - intersection_y1).clamp(min=0)
    )

    pred_area = (
        (pred_x2 - pred_x1).clamp(min=0)
        *
        (pred_y2 - pred_y1).clamp(min=0)
    )

    target_area = (
        (target_x2 - target_x1).clamp(min=0)
        *
        (target_y2 - target_y1).clamp(min=0)
    )

    union = pred_area + target_area - intersection

    return intersection / (union + 1e-7)


def calculate_loss(predicted, target):

    smooth_loss = F.smooth_l1_loss(
        predicted,
        target
    )

    iou = calculate_iou(predicted, target)

    iou_loss = 1 - iou.mean()

    return smooth_loss + 0.5 * iou_loss, iou


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = InstanceVGModel().to(device)

    # Load baseline weights except the old grounding head
    checkpoint = torch.load(
        "models/instancevg_baseline.pth",
        map_location=device,
        weights_only=True
    )

    baseline_weights = checkpoint["model_state_dict"]

    compatible_weights = {
        key: value
        for key, value in baseline_weights.items()
        if not key.startswith("grounding_head.")
    }

    result = model.load_state_dict(
        compatible_weights,
        strict=False
    )

    print("Reused baseline weights:", len(compatible_weights))
    print("Missing keys:", result.missing_keys)
    print("Unexpected keys:", result.unexpected_keys)

    # Freeze visual and text encoders
    for parameter in model.visual_encoder.parameters():
        parameter.requires_grad = False

    for parameter in model.text_encoder.parameters():
        parameter.requires_grad = False

    # Train fusion and the new grounding head
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters)
    )

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=0.0001
    )

    train_loader = create_dataloader(
        split="train",
        batch_size=1,
        shuffle=True
    )

    val_loader = create_dataloader(
        split="val",
        batch_size=1,
        shuffle=False
    )

    max_train_samples = 100
    max_val_samples = 20
    epochs = 3

    best_val_loss = float("inf")

    os.makedirs("models", exist_ok=True)

    for epoch in range(epochs):

        model.train()

        # Keep frozen encoders in evaluation mode
        model.visual_encoder.eval()
        model.text_encoder.eval()

        train_loss_total = 0.0

        for index, batch in enumerate(train_loader):

            if index >= max_train_samples:
                break

            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["bbox"].to(device)

            optimizer.zero_grad()

            predictions = model(
                images,
                input_ids,
                attention_mask
            )

            loss, _ = calculate_loss(
                predictions["bbox"],
                targets
            )

            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()

        average_train_loss = (
            train_loss_total / max_train_samples
        )

        model.eval()

        val_loss_total = 0.0
        val_ious = []

        with torch.no_grad():

            for index, batch in enumerate(val_loader):

                if index >= max_val_samples:
                    break

                images = batch["image"].to(device)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                targets = batch["bbox"].to(device)

                predictions = model(
                    images,
                    input_ids,
                    attention_mask
                )

                loss, iou = calculate_loss(
                    predictions["bbox"],
                    targets
                )

                val_loss_total += loss.item()
                val_ious.append(iou.item())

        average_val_loss = (
            val_loss_total / max_val_samples
        )

        mean_iou = sum(val_ious) / len(val_ious)

        success_rate = sum(
            value >= 0.5 for value in val_ious
        ) / len(val_ious)

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("Training loss:", round(average_train_loss, 6))
        print("Validation loss:", round(average_val_loss, 6))
        print("Mean IoU:", round(mean_iou, 4))
        print("Localization success @ 0.5:", round(success_rate, 4))

        if average_val_loss < best_val_loss:

            best_val_loss = average_val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_loss": best_val_loss
                },
                "models/instancevg_v2.pth"
            )

            print("V2 checkpoint saved.")


if __name__ == "__main__":
    main()