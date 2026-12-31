import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from src.instancevg_model import InstanceVGModel


def main():

    device = torch.device("cpu")

    # Load dataset records
    import json

    with open(
        "data/processed/refcoco_records.json",
        "r",
        encoding="utf-8"
    ) as file:
        records = json.load(file)

    # Select a validation sample
    val_records = [
        record for record in records
        if record["split"] == "val"
    ]

    sample = val_records[0]

    # Load image
    image_path = "data/train2014/" + sample["image_file"]

    image = Image.open(image_path).convert("RGB")

    original_width, original_height = image.size

    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image_tensor = transform(image).unsqueeze(0)

    # Tokenize expression
    tokenizer = AutoTokenizer.from_pretrained(
        "google/mobilebert-uncased"
    )

    encoded = tokenizer(
        sample["expression"],
        max_length=40,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    # Load model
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

    # Generate prediction
    with torch.no_grad():

        prediction = model(
            image_tensor.to(device),
            encoded["input_ids"].to(device),
            encoded["attention_mask"].to(device)
        )

    predicted_box = prediction["bbox"][0].cpu().tolist()

    # Ground-truth box: COCO x, y, width, height
    x, y, width, height = sample["bbox"]

    # Convert ground truth to normalized center format
    target_box = [
        (x + width / 2) / original_width,
        (y + height / 2) / original_height,
        width / original_width,
        height / original_height
    ]

    def convert_to_corners(box):

        cx, cy, w, h = box

        x1 = (cx - w / 2) * original_width
        y1 = (cy - h / 2) * original_height
        box_width = w * original_width
        box_height = h * original_height

        return x1, y1, box_width, box_height

    pred_x, pred_y, pred_w, pred_h = convert_to_corners(
        predicted_box
    )

    gt_x, gt_y, gt_w, gt_h = convert_to_corners(
        target_box
    )

    # Display image and bounding boxes
    figure, axis = plt.subplots(1, 1, figsize=(10, 8))

    axis.imshow(image)

    predicted_rectangle = patches.Rectangle(
        (pred_x, pred_y),
        pred_w,
        pred_h,
        linewidth=2,
        edgecolor="red",
        facecolor="none",
        label="Predicted box"
    )

    actual_rectangle = patches.Rectangle(
        (gt_x, gt_y),
        gt_w,
        gt_h,
        linewidth=2,
        edgecolor="lime",
        facecolor="none",
        label="Ground-truth box"
    )

    axis.add_patch(predicted_rectangle)
    axis.add_patch(actual_rectangle)

    axis.set_title(
        "Expression: " + sample["expression"]
    )

    axis.legend()
    axis.axis("off")

    plt.tight_layout()
    plt.savefig(
        "models/prediction_visualization.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()

    print("Expression:", sample["expression"])
    print("Predicted box:", predicted_box)
    print("Ground-truth box:", target_box)
    print("Confidence:", prediction["confidence"][0].item())
    print("Visualization saved to models/prediction_visualization.png")


if __name__ == "__main__":
    main()