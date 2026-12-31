import os
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from PIL import Image

from src.instancevg_model import InstanceVGModel
from src.dataset_loader import RefCOCODataset


def calculate_iou(predicted, target):

    px1 = predicted[0] - predicted[2] / 2
    py1 = predicted[1] - predicted[3] / 2
    px2 = predicted[0] + predicted[2] / 2
    py2 = predicted[1] + predicted[3] / 2

    tx1 = target[0] - target[2] / 2
    ty1 = target[1] - target[3] / 2
    tx2 = target[0] + target[2] / 2
    ty2 = target[1] + target[3] / 2

    ix1 = max(px1, tx1)
    iy1 = max(py1, ty1)
    ix2 = min(px2, tx2)
    iy2 = min(py2, ty2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    pred_area = (
        max(0, px2 - px1) *
        max(0, py2 - py1)
    )

    target_area = (
        max(0, tx2 - tx1) *
        max(0, ty2 - ty1)
    )

    union = pred_area + target_area - intersection

    return intersection / (union + 1e-7)


def draw_box(ax, bbox, image_width, image_height, color, label):

    cx, cy, width, height = bbox

    x1 = (cx - width / 2) * image_width
    y1 = (cy - height / 2) * image_height

    rectangle = patches.Rectangle(
        (x1, y1),
        width * image_width,
        height * image_height,
        linewidth=2,
        edgecolor=color,
        facecolor="none",
        label=label
    )

    ax.add_patch(rectangle)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    dataset = RefCOCODataset(split="val")

    # Reproduce the same deterministic 100-sample selection
    generator = torch.Generator().manual_seed(42)

    selected_indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:100].tolist()

    # Evaluation samples 1, 2 and 100
    positions = [0, 1, 99]

    model = InstanceVGModel().to(device)

    checkpoint = torch.load(
        "models/instancevg_v2_extended.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))

    for ax, position in zip(axes, positions):

        dataset_index = selected_indices[position]

        record = dataset.records[dataset_index]
        sample = dataset[dataset_index]

        image_path = os.path.join(
            dataset.image_dir,
            record["image_file"]
        )

        image = Image.open(image_path).convert("RGB")

        image_width, image_height = image.size

        with torch.no_grad():

            predictions = model(
                sample["image"].unsqueeze(0).to(device),
                sample["input_ids"].unsqueeze(0).to(device),
                sample["attention_mask"].unsqueeze(0).to(device)
            )

        predicted_bbox = (
            predictions["bbox"][0].cpu().tolist()
        )

        target_bbox = sample["bbox"].tolist()

        iou = calculate_iou(
            predicted_bbox,
            target_bbox
        )

        print(
            f"Evaluation sample {position + 1}: "
            f"IoU = {iou:.4f}"
        )

        ax.imshow(image)

        draw_box(
            ax,
            predicted_bbox,
            image_width,
            image_height,
            "red",
            "V2 Prediction"
        )

        draw_box(
            ax,
            target_bbox,
            image_width,
            image_height,
            "lime",
            "Ground Truth"
        )

        ax.set_title(
            f"Sample {position + 1}\n"
            f"IoU: {iou:.4f}\n"
            f"{record['expression']}",
            fontsize=10
        )

        ax.legend(fontsize=8)
        ax.axis("off")

    plt.tight_layout()

    output_path = "models/v2_extended_comparison_visualization.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("\nVisualization saved to:", output_path)

    plt.show()


if __name__ == "__main__":
    main()