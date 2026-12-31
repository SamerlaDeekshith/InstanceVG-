import os
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset

from src.instancevg_model import InstanceVGModel
from src.dataset_loader import RefCOCODataset


def calculate_iou(predicted, target):

    # Convert center coordinates to corner coordinates
    pred_x1 = predicted[:, 0] - predicted[:, 2] / 2
    pred_y1 = predicted[:, 1] - predicted[:, 3] / 2
    pred_x2 = predicted[:, 0] + predicted[:, 2] / 2
    pred_y2 = predicted[:, 1] + predicted[:, 3] / 2

    target_x1 = target[:, 0] - target[:, 2] / 2
    target_y1 = target[:, 1] - target[:, 3] / 2
    target_x2 = target[:, 0] + target[:, 2] / 2
    target_y2 = target[:, 1] + target[:, 3] / 2

    # Intersection
    inter_x1 = torch.maximum(pred_x1, target_x1)
    inter_y1 = torch.maximum(pred_y1, target_y1)
    inter_x2 = torch.minimum(pred_x2, target_x2)
    inter_y2 = torch.minimum(pred_y2, target_y2)

    inter_width = (inter_x2 - inter_x1).clamp(min=0)
    inter_height = (inter_y2 - inter_y1).clamp(min=0)

    intersection = inter_width * inter_height

    # Areas
    pred_area = (
        (pred_x2 - pred_x1).clamp(min=0)
        * (pred_y2 - pred_y1).clamp(min=0)
    )

    target_area = (
        (target_x2 - target_x1).clamp(min=0)
        * (target_y2 - target_y1).clamp(min=0)
    )

    union = pred_area + target_area - intersection

    iou = intersection / (union + 1e-7)

    return iou


def calculate_combined_loss(predicted, target):

    smooth_l1 = nn.functional.smooth_l1_loss(
        predicted,
        target
    )

    iou = calculate_iou(predicted, target)

    iou_loss = 1 - iou.mean()

    total_loss = smooth_l1 + 0.5 * iou_loss

    return total_loss, smooth_l1, iou_loss


def main():

    device = torch.device("cpu")

    print("Device:", device)

    # Training configuration
    epochs = 3
    max_train_samples = 100
    max_val_samples = 20
    batch_size = 1
    learning_rate = 0.0001

    # Load datasets
    train_dataset = RefCOCODataset(split="train")
    val_dataset = RefCOCODataset(split="val")

    # Select reproducible subsets
    generator = torch.Generator().manual_seed(42)

    train_indices = torch.randperm(
        len(train_dataset),
        generator=generator
    )[:max_train_samples].tolist()

    val_indices = torch.randperm(
        len(val_dataset),
        generator=generator
    )[:max_val_samples].tolist()

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Initialize model
    model = InstanceVGModel().to(device)

    checkpoint_path = "models/instancevg_stage1.pth"

    if os.path.exists(checkpoint_path):

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        print("Loaded previous model checkpoint.")

    # Freeze pretrained encoders
    for parameter in model.visual_encoder.parameters():
        parameter.requires_grad = False

    for parameter in model.text_encoder.parameters():
        parameter.requires_grad = False

    # Train fusion and grounding modules
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters)
    )

    optimizer = optim.AdamW(
        trainable_parameters,
        lr=learning_rate
    )

    best_val_loss = float("inf")

    # Training loop
    for epoch in range(epochs):

        model.train()
        model.visual_encoder.eval()
        model.text_encoder.eval()

        total_train_loss = 0

        for batch in train_loader:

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

            predicted_boxes = predictions["bbox"]

            loss, smooth_l1, iou_loss = calculate_combined_loss(
                predicted_boxes,
                targets
            )

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        average_train_loss = (
            total_train_loss / len(train_loader)
        )

        # Validation
        model.eval()

        total_val_loss = 0
        total_iou = 0
        precision_at_05 = 0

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

                predicted_boxes = predictions["bbox"]

                loss, _, _ = calculate_combined_loss(
                    predicted_boxes,
                    targets
                )

                iou = calculate_iou(
                    predicted_boxes,
                    targets
                )

                total_val_loss += loss.item()
                total_iou += iou.mean().item()

                if iou.item() >= 0.5:
                    precision_at_05 += 1

        average_val_loss = (
            total_val_loss / len(val_loader)
        )

        mean_iou = total_iou / len(val_loader)

        precision_at_05 = (
            precision_at_05 / len(val_loader)
        )

        print(f"\nEpoch {epoch + 1}/{epochs}")
        print(f"Training Loss: {average_train_loss:.6f}")
        print(f"Validation Loss: {average_val_loss:.6f}")
        print(f"Mean IoU: {mean_iou:.4f}")
        print(f"Precision@0.5: {precision_at_05:.4f}")

        # Save best model
        if average_val_loss < best_val_loss:

            best_val_loss = average_val_loss

            os.makedirs("models", exist_ok=True)

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "best_val_loss": best_val_loss
                },
                checkpoint_path
            )

            print("Best model checkpoint saved.")

    print("\nTraining completed.")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    main()