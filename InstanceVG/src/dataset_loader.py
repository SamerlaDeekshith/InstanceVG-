import json
import os

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoTokenizer


class RefCOCODataset(Dataset):

    def __init__(
        self,
        records_path="data/processed/refcoco_records.json",
        image_dir="data/train2014",
        split="train",
        max_length=40
    ):

        with open(records_path, "r", encoding="utf-8") as file:
            all_records = json.load(file)

        self.records = [
            record for record in all_records
            if record["split"] == split
        ]

        self.image_dir = image_dir
        self.tokenizer = AutoTokenizer.from_pretrained(
            "google/mobilebert-uncased"
        )

        self.max_length = max_length

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        print("Dataset split:", split)
        print("Number of records:", len(self.records))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image_path = os.path.join(
            self.image_dir,
            record["image_file"]
        )

        image = Image.open(image_path).convert("RGB")

        original_width, original_height = image.size

        image_tensor = self.transform(image)

        expression = record["expression"]

        encoded = self.tokenizer(
            expression,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Original COCO bounding box: x, y, width, height
        x, y, width, height = record["bbox"]

        # Convert to normalized center coordinates
        center_x = (x + width / 2) / original_width
        center_y = (y + height / 2) / original_height

        normalized_width = width / original_width
        normalized_height = height / original_height

        bbox = torch.tensor(
            [
                center_x,
                center_y,
                normalized_width,
                normalized_height
            ],
            dtype=torch.float32
        )

        return {
            "image": image_tensor,
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "bbox": bbox
        }


def create_dataloader(
    split="train",
    batch_size=1,
    shuffle=None,
    num_workers=0
):

    dataset = RefCOCODataset(split=split)

    if shuffle is None:
        shuffle = split == "train"

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )

    return loader