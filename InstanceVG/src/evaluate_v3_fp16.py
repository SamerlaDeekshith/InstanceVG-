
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


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    dataset = RefCOCODataset(split="val")

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:100].tolist()

    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=False
    )

    model = InstanceVGModel().to(device)

    state_dict = torch.load(
        "models/instancevg_v3_fp16.pth",
        map_location=device,
        weights_only=True
    )

    # Convert stored FP16 weights to FP32 for CPU inference
    state_dict = {
        key: value.float() if value.is_floating_point() else value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict)

    model.eval()

    all_ious = []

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

            iou = calculate_iou(
                predictions["bbox"],
                targets
            )

            all_ious.append(iou.item())

            print(
                f"Sample {index + 1:03d}: "
                f"IoU = {iou.item():.4f}"
            )

    mean_iou = sum(all_ious) / len(all_ious)

    successful = sum(
        value >= 0.5 for value in all_ious
    )

    success_rate = successful / len(all_ious)

    print("\n========== V3 FP16-STORED WEIGHTS EVALUATION ==========")
    print("Evaluated samples:", len(all_ious))
    print("Mean IoU:", round(mean_iou, 4))
    print("Localization success @ 0.5:", round(success_rate, 4))
    print("Successful predictions:", successful, "/", len(all_ious))


if __name__ == "__main__":
    main()
