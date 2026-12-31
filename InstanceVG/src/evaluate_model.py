import torch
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

    inter_x1 = torch.maximum(pred_x1, target_x1)
    inter_y1 = torch.maximum(pred_y1, target_y1)
    inter_x2 = torch.minimum(pred_x2, target_x2)
    inter_y2 = torch.minimum(pred_y2, target_y2)

    intersection = (
        (inter_x2 - inter_x1).clamp(min=0)
        * (inter_y2 - inter_y1).clamp(min=0)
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


def main():

    device = torch.device("cpu")

    print("Device:", device)

    # Load validation dataset
    dataset = RefCOCODataset(split="val")

    # Select 20 reproducible validation samples
    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:100].tolist()

    validation_subset = Subset(dataset, indices)

    loader = DataLoader(
        validation_subset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    # Load trained model
    model = InstanceVGModel().to(device)

    checkpoint = torch.load(
        "models/instancevg_stage1.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    total_iou = 0
    successful_predictions = 0

    print("\nIndividual validation results")
    print("-" * 60)

    with torch.no_grad():

        for index, batch in enumerate(loader):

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

            iou = calculate_iou(
                predicted_boxes,
                targets
            ).item()

            confidence = predictions["confidence"].item()

            total_iou += iou

            if iou >= 0.5:
                successful_predictions += 1

            print(
                f"Sample {index + 1:02d} | "
                f"IoU: {iou:.4f} | "
                f"Confidence: {confidence:.4f}"
            )

    mean_iou = total_iou / len(loader)

    precision_at_05 = (
        successful_predictions / len(loader)
    )

    print("\n" + "=" * 45)
    print("VALIDATION SUMMARY")
    print("=" * 45)

    print("Total samples:", len(loader))
    print(f"Mean IoU: {mean_iou:.4f}")
    print(
        f"Precision@0.5: {precision_at_05:.4f}"
    )
    print(
        "Successful predictions (IoU >= 0.5):",
        successful_predictions
    )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()