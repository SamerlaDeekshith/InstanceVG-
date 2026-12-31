import json
import os
import torch
import timm

from PIL import Image
from torchvision import transforms
from transformers import AutoModel, AutoTokenizer


# Project paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORDS_PATH = os.path.join(ROOT, "data", "processed", "refcoco_records.json")
IMAGE_DIR = os.path.join(ROOT, "data", "train2014")

# Device
device = torch.device("cpu")

# Load dataset
with open(RECORDS_PATH, "r", encoding="utf-8") as f:
    records = json.load(f)

# Load visual backbone
vision_model = timm.create_model(
    "mobilenetv4_conv_small.e1200_r224_in1k",
    pretrained=True,
    features_only=True
)
vision_model.eval().to(device)

# Load text backbone
model_name = "google/mobilebert-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)
text_model = AutoModel.from_pretrained(
    model_name,
    output_hidden_states=True
)
text_model.eval().to(device)

# Image preprocessing
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Select a small sample for the first test
sample_records = records[:5]

print("Dataset records:", len(records))
print("Testing feature extraction on:", len(sample_records), "samples")


with torch.no_grad():
    for i, record in enumerate(sample_records):

        image_path = os.path.join(
            IMAGE_DIR,
            record["image_file"]
        )

        image = Image.open(image_path).convert("RGB")
        image_tensor = image_transform(image).unsqueeze(0).to(device)

        visual_features = vision_model(image_tensor)

        encoded = tokenizer(
            record["expression"],
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        text_output = text_model(**encoded)

        text_features = text_output.hidden_states[22]

        print("\nSample:", i + 1)
        print("Expression:", record["expression"])
        print("Visual feature levels:", len(visual_features))

        for level, feature in enumerate(visual_features, start=1):
            print(f"Visual level {level} shape:", tuple(feature.shape))

        print("Text feature shape:", tuple(text_features.shape))
        print(
            "Visual features finite:",
            all(torch.isfinite(feature).all().item() for feature in visual_features)
        )
        print("Text features finite:", torch.isfinite(text_features).all().item())

print("\nFeature extraction test completed.")