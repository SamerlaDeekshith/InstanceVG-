
import torch
import time
import statistics
from torch.utils.data import DataLoader, Subset

from src.instancevg_model import InstanceVGModel
from src.dataset_loader import RefCOCODataset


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

    checkpoint = torch.load(
        "models/instancevg_v3.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Prepare inputs
    batches = []

    for batch in loader:
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = batch["bbox"].to(device)

        batches.append(
            (images, input_ids, attention_mask, targets)
        )

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Warm-up: 5 predictions
    print("\nRunning 5 warm-up predictions...")

    with torch.no_grad():
        for i in range(5):
            images, input_ids, attention_mask, _ = batches[0]
            _ = model(images, input_ids, attention_mask)

    synchronize()

    print("Warm-up completed.")

    # Measure inference time
    inference_times = []
    all_ious = []

    print("\nBenchmarking 100 images...")

    with torch.no_grad():

        for index, batch in enumerate(batches):

            images, input_ids, attention_mask, targets = batch

            synchronize()
            start_time = time.perf_counter()

            predictions = model(
                images,
                input_ids,
                attention_mask
            )

            synchronize()
            end_time = time.perf_counter()

            elapsed = end_time - start_time

            inference_times.append(elapsed * 1000)

            # Calculate IoU
            pred = predictions["bbox"]

            px1 = pred[:, 0] - pred[:, 2] / 2
            py1 = pred[:, 1] - pred[:, 3] / 2
            px2 = pred[:, 0] + pred[:, 2] / 2
            py2 = pred[:, 1] + pred[:, 3] / 2

            tx1 = targets[:, 0] - targets[:, 2] / 2
            ty1 = targets[:, 1] - targets[:, 3] / 2
            tx2 = targets[:, 0] + targets[:, 2] / 2
            ty2 = targets[:, 1] + targets[:, 3] / 2

            ix1 = torch.maximum(px1, tx1)
            iy1 = torch.maximum(py1, ty1)
            ix2 = torch.minimum(px2, tx2)
            iy2 = torch.minimum(py2, ty2)

            intersection = (
                (ix2 - ix1).clamp(min=0)
                * (iy2 - iy1).clamp(min=0)
            )

            pred_area = (
                (px2 - px1).clamp(min=0)
                * (py2 - py1).clamp(min=0)
            )

            target_area = (
                (tx2 - tx1).clamp(min=0)
                * (ty2 - ty1).clamp(min=0)
            )

            union = pred_area + target_area - intersection

            iou = intersection / (union + 1e-7)
            all_ious.append(iou.item())

            print(
                f"Image {index + 1:03d}: "
                f"{elapsed * 1000:.2f} ms"
            )

    # Benchmark results
    avg_time = statistics.mean(inference_times)
    min_time = min(inference_times)
    max_time = max(inference_times)
    median_time = statistics.median(inference_times)

    fps = 1000 / avg_time
    mean_iou = statistics.mean(all_ious)

    print("\n========== V3 FP32 BENCHMARK ==========")
    print("Device:", device)
    print("Images tested:", len(inference_times))
    print("Average inference time:", round(avg_time, 2), "ms")
    print("Median inference time:", round(median_time, 2), "ms")
    print("Minimum inference time:", round(min_time, 2), "ms")
    print("Maximum inference time:", round(max_time, 2), "ms")
    print("FPS:", round(fps, 2))
    print("Mean IoU:", round(mean_iou, 4))


if __name__ == "__main__":
    main()
