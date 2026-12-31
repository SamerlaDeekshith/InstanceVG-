
import os
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset

from src.instancevg_model import InstanceVGModel
from src.dataset_loader import RefCOCODataset


def calculate_iou(predicted, target):

    pred_x1 = predicted[:, 0] - predicted[:, 2] / 2
    pred_y1 = predicted[:, 1] - predicted[:, 3] / 2
    pred_x2 = predicted[:, 0] + predicted[:, 2] / 2
    pred_y2 = predicted[:, 1] + predicted[:, 3] / 2

    target_x1 = target[:, 0] - target[:, 2] / 2
    target_y1 = target[:, 1] - target[:, 3] / 2
    target_x2 = target[:, 0] + target[:, 2] / 2
    target_y2 = target[:, 1] + target[:, 3] / 2

    ix1 = torch.maximum(pred_x1, target_x1)
    iy1 = torch.maximum(pred_y1, target_y1)
    ix2 = torch.minimum(pred_x2, target_x2)
    iy2 = torch.minimum(pred_y2, target_y2)

    intersection = (
        (ix2 - ix1).clamp(min=0)
        * (iy2 - iy1).clamp(min=0)
    )

    pred_area = (
        (pred_x2 - pred_x1).clamp(min=0)
        * (pred_y2 - pred_y1).clamp(min=0)
    )

    target_area = (
        (target_x2 - target_x1).clamp(min=0)
        * (target_y2 - target_y1).clamp(min=0)
    )

    union = pred_area + target_area - intersection

    return intersection / (union + 1e-7)


def calculate_loss(predicted, target):

    smooth_loss = F.smooth_l1_loss(
        predicted,
        target
    )

    iou = calculate_iou(predicted, target)

    return smooth_loss + 0.5 * (1 - iou.mean()), iou


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = InstanceVGModel().to(device)

    # Continue from the trained V2 checkpoint
    checkpoint = torch.load(
        "models/instancevg_v2.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Loaded V2 checkpoint.")
    print("Previous best epoch:", checkpoint["epoch"])
    print(
        "Previous validation loss:",
        checkpoint["best_val_loss"]
    )

    # Freeze visual and text encoders
    for parameter in model.visual_encoder.parameters():
        parameter.requires_grad = False

    for parameter in model.text_encoder.parameters():
        parameter.requires_grad = False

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

    # Load datasets
    train_dataset = RefCOCODataset(split="train")
    val_dataset = RefCOCODataset(split="val")

    # Select reproducible subsets
    train_generator = torch.Generator().manual_seed(42)
    val_generator = torch.Generator().manual_seed(42)

    train_indices = torch.randperm(
        len(train_dataset),
        generator=train_generator
    )[:1000].tolist()

    val_indices = torch.randperm(
        len(val_dataset),
        generator=val_generator
    )[:100].tolist()

    train_subset = Subset(
        train_dataset,
        train_indices
    )

    val_subset = Subset(
        val_dataset,
        val_indices
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=1,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    epochs = 5
    best_val_loss = float("inf")

    output_path = "models/instancevg_v2_extended.pth"

    os.makedirs("models", exist_ok=True)

    for epoch in range(epochs):

        model.train()

        # Keep frozen encoders in evaluation mode
        model.visual_encoder.eval()
        model.text_encoder.eval()

        train_loss_total = 0.0

        for index, batch in enumerate(train_loader):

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

            if (index + 1) % 100 == 0:
                print(
                    f"Training samples: {index + 1}/1000"
                )

        average_train_loss = train_loss_total / 1000

        model.eval()

        val_loss_total = 0.0
        val_ious = []

        with torch.no_grad():

            for batch in val_loader:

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

        average_val_loss = val_loss_total / 100

        mean_iou = sum(val_ious) / len(val_ious)

        success_rate = sum(
            value >= 0.5 for value in val_ious
        ) / len(val_ious)

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("Training loss:", round(average_train_loss, 6))
        print("Validation loss:", round(average_val_loss, 6))
        print("Mean IoU:", round(mean_iou, 4))
        print(
            "Localization success @ 0.5:",
            round(success_rate, 4)
        )

        if average_val_loss < best_val_loss:

            best_val_loss = average_val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_loss": best_val_loss
                },
                output_path
            )

            print("Extended V2 checkpoint saved.")

    print("\nExtended training completed.")
    print("Best validation loss:", round(best_val_loss, 6))
    print("Checkpoint:", output_path)


if __name__ == "__main__":
    main()
