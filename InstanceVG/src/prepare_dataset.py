import os
import json
import pickle
import random

DATA_DIR = r"C:\Users\pranw\InstanceVG\data"
OUTPUT_DIR = r"C:\Users\pranw\InstanceVG\data\processed"

REFS_PATH = os.path.join(DATA_DIR, "refcoco", "refs(unc).p")
INSTANCES_PATH = os.path.join(DATA_DIR, "refcoco", "instances.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load referring expressions
with open(REFS_PATH, "rb") as file:
    refs = pickle.load(file)

# Load COCO image and object annotations
with open(INSTANCES_PATH, "r", encoding="utf-8") as file:
    instances = json.load(file)

image_map = {
    image["id"]: image["file_name"]
    for image in instances["images"]
}

annotation_map = {
    annotation["id"]: annotation
    for annotation in instances["annotations"]
}

records = []

for ref in refs:
    image_id = ref["image_id"]
    annotation_id = ref["ann_id"]

    image_name = image_map.get(image_id)
    annotation = annotation_map.get(annotation_id)

    if image_name is None or annotation is None:
        continue

    # COCO bounding boxes use [x, y, width, height]
    x, y, width, height = annotation["bbox"]

    for sentence in ref["sentences"]:
        records.append({
            "image_id": image_id,
            "image_file": image_name,
            "annotation_id": annotation_id,
            "expression": sentence["sent"],
            "bbox": [x, y, width, height],
            "category_id": ref["category_id"],
            "split": ref["split"]
        })

# Use a fixed seed so the sample is reproducible
random.seed(42)
random.shuffle(records)

output_path = os.path.join(OUTPUT_DIR, "refcoco_records.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False)

print("Dataset preparation completed.")
print("Total expression records:", len(records))
print("Output file:", output_path)
print("Example record:")
print(json.dumps(records[0], indent=2))
