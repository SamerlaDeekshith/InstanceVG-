
import time
import statistics
import numpy as np
import onnxruntime as ort

from torch.utils.data import DataLoader, Subset
from src.dataset_loader import RefCOCODataset


def calculate_iou(pred, target):

    px1 = pred[0] - pred[2] / 2
    py1 = pred[1] - pred[3] / 2
    px2 = pred[0] + pred[2] / 2
    py2 = pred[1] + pred[3] / 2

    tx1 = target[0] - target[2] / 2
    ty1 = target[1] - target[3] / 2
    tx2 = target[0] + target[2] / 2
    ty2 = target[1] + target[3] / 2

    ix1 = max(px1, tx1)
    iy1 = max(py1, ty1)
    ix2 = min(px2, tx2)
    iy2 = min(py2, ty2)

    intersection = (
        max(0, ix2 - ix1) * max(0, iy2 - iy1)
    )

    pred_area = max(0, px2 - px1) * max(0, py2 - py1)
    target_area = max(0, tx2 - tx1) * max(0, ty2 - ty1)

    union = pred_area + target_area - intersection

    return intersection / (union + 1e-7)


def main():

    print("Execution provider: CPU")

    dataset = RefCOCODataset(split="val")

    generator = __import__("torch").Generator().manual_seed(42)

    indices = __import__("torch").randperm(
        len(dataset),
        generator=generator
    )[:100].tolist()

    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=False
    )

    print("Dataset split: val")
    print("Number of images:", len(subset))

    print("\nLoading ONNX model...")

    session = ort.InferenceSession(
        "models/instancevg_v3.onnx",
        providers=["CPUExecutionProvider"]
    )

    print("ONNX model loaded.")

    batches = []

    for batch in loader:

        batches.append((
            batch["image"].numpy(),
            batch["input_ids"].numpy(),
            batch["attention_mask"].numpy(),
            batch["bbox"].numpy()[0]
        ))

    # Warm-up
    print("\nRunning 5 warm-up predictions...")

    images, input_ids, attention_mask, _ = batches[0]

    for _ in range(5):

        session.run(
            None,
            {
                "images": images,
                "input_ids": input_ids,
                "attention_mask": attention_mask
            }
        )

    print("Warm-up completed.")

    inference_times = []
    all_ious = []

    print("\nBenchmarking 100 images...")

    for index, batch in enumerate(batches):

        images, input_ids, attention_mask, target = batch

        start_time = time.perf_counter()

        outputs = session.run(
            None,
            {
                "images": images,
                "input_ids": input_ids,
                "attention_mask": attention_mask
            }
        )

        end_time = time.perf_counter()

        elapsed = end_time - start_time

        inference_times.append(elapsed * 1000)

        pred = outputs[0][0]

        iou = calculate_iou(pred, target)
        all_ious.append(iou)

        print(
            f"Image {index + 1:03d}: "
            f"{elapsed * 1000:.2f} ms"
        )

    avg_time = statistics.mean(inference_times)
    min_time = min(inference_times)
    max_time = max(inference_times)
    median_time = statistics.median(inference_times)

    fps = 1000 / avg_time
    mean_iou = statistics.mean(all_ious)

    print("\n========== V3 ONNX BENCHMARK ==========")
    print("Execution provider: CPU")
    print("Images tested:", len(inference_times))
    print("Average inference time:", round(avg_time, 2), "ms")
    print("Median inference time:", round(median_time, 2), "ms")
    print("Minimum inference time:", round(min_time, 2), "ms")
    print("Maximum inference time:", round(max_time, 2), "ms")
    print("FPS:", round(fps, 2))
    print("Mean IoU:", round(mean_iou, 4))


if __name__ == "__main__":
    main()
