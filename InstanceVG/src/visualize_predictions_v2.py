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

    predicted_area = (
        max(0, px2 - px1) *
        max(0, py2 - py1)
    )

    target_area = (
        max(0, tx2 - tx1) *
        max(0, ty2 - ty1)
    )

    union = predicted_area + target_area - intersection

    return intersection / (union + 1e-7)


def draw_box(ax, bbox, image_width, image_height, color, label):

    cx, cy, width, height = bbox

    x1 = (cx - width / 2) * image_width
    y1 = (cy - height / 2) * image_height

    box_width = width * image_width
    box_height = height * image_height

    rectangle = patches.Rectangle(
        (x1, y1),
        box_width,
        box_height,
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

    record = dataset.records[0]
    sample = dataset[0]

    image_path = os.path.join(
        dataset.image_dir,
        record["image_file"]
    )

    image = Image.open(image_path).convert("RGB")

    image_width, image_height = image.size

    model = InstanceVGModel().to(device)

    checkpoint = torch.load(
        "models/instancevg_v2.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():

        predictions = model(
            sample["image"].unsqueeze(0).to(device),
            sample["input_ids"].unsqueeze(0).to(device),
            sample["attention_mask"].unsqueeze(0).to(device)
        )

    predicted_bbox = predictions["bbox"][0].cpu().tolist()
    target_bbox = sample["bbox"].tolist()

    iou = calculate_iou(
        predicted_bbox,
        target_bbox
    )

    print("\nExpression:", record["expression"])
    print("Predicted bounding box:", predicted_bbox)
    print("Ground truth bounding box:", target_bbox)
    print("IoU:", round(iou, 4))

    fig, ax = plt.subplots(figsize=(12, 8))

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
        f"InstanceVG V2 | IoU: {iou:.4f}\n"
        f"Expression: {record['expression']}"
    )

    ax.legend()
    ax.axis("off")

    plt.tight_layout()

    os.makedirs("models", exist_ok=True)

    output_path = "models/prediction_visualization_v2.png"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("\nVisualization saved to:", output_path)

    plt.show()


if __name__ == "__main__":
    main()