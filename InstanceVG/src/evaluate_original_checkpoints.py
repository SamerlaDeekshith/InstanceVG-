"""Evaluate source-compatible legacy regression checkpoints on full testA/testB.

These checkpoints predict boxes directly, so this script reports localization
metrics. It does not call that score candidate-selection accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoTokenizer

from src.baseline_models import CNNLSTMModel, CNNTransformerModel
from src.instancevg_model import InstanceVGModel


class CleanRefCOCOTest(Dataset):
    def __init__(self, records_path, instances_path, image_dir, split, tokenizer, max_length=40):
        records = json.loads(Path(records_path).read_text(encoding="utf-8"))
        instances = json.loads(Path(instances_path).read_text(encoding="utf-8"))
        image_sizes = {int(x["id"]): (int(x["width"]), int(x["height"])) for x in instances["images"]}
        unique, seen = [], set()
        for row in records:
            if row.get("split") != split:
                continue
            key = (row["image_id"], row["annotation_id"], row["expression"])
            if key not in seen:
                seen.add(key)
                unique.append(row)
        self.rows = [r for r in unique if int(r["image_id"]) in image_sizes]
        self.image_sizes = image_sizes
        self.image_dir = Path(image_dir)
        enc = tokenizer([r["expression"] for r in self.rows], max_length=max_length,
                        padding="max_length", truncation=True, return_tensors="pt")
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(self.image_dir / r["image_file"]) as opened:
            image = self.transform(opened.convert("RGB"))
        w, h = self.image_sizes[int(r["image_id"])]
        x, y, bw, bh = map(float, r["bbox"])
        target = torch.tensor([(x+bw/2)/w, (y+bh/2)/h, bw/w, bh/h], dtype=torch.float32)
        return {"image": image, "input_ids": self.input_ids[i],
                "attention_mask": self.attention_mask[i], "bbox": target}


def box_iou(a, b):
    p1, p2 = a[:, :2]-a[:, 2:]/2, a[:, :2]+a[:, 2:]/2
    t1, t2 = b[:, :2]-b[:, 2:]/2, b[:, :2]+b[:, 2:]/2
    inter = (torch.minimum(p2, t2)-torch.maximum(p1, t1)).clamp(min=0).prod(-1)
    pa = (p2-p1).clamp(min=0).prod(-1)
    ta = (t2-t1).clamp(min=0).prod(-1)
    return inter/(pa+ta-inter+1e-8)


SPECS = [
    ("cnn_lstm", "MobileNetV4 + LSTM regression", "models/cnn_lstm.pth", "cnn_lstm"),
    ("cnn_transformer", "MobileNetV4 + Transformer regression", "models/cnn_transformer.pth", "cnn_transformer"),
    ("instancevg_v3_fp32", "MobileNetV4 + MobileBERT regression", "models/instancevg_v3.pth", "v3_fp32"),
    ("instancevg_v3_fp16", "MobileNetV4 + MobileBERT FP16-stored regression", "models/instancevg_v3_fp16.pth", "v3_fp16"),
    ("instancevg_v3_int8", "MobileNetV4 + MobileBERT dynamic-INT8 regression", "models/instancevg_v3_int8.pth", "v3_int8"),
]


def build_model(kind, checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if kind == "cnn_lstm":
        model = CNNLSTMModel()
        model.load_state_dict(state["model_state_dict"], strict=True)
    elif kind == "cnn_transformer":
        model = CNNTransformerModel()
        model.load_state_dict(state["model_state_dict"], strict=True)
    else:
        model = InstanceVGModel()
        if kind == "v3_fp32":
            model.load_state_dict(state["model_state_dict"], strict=True)
        elif kind == "v3_fp16":
            state = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                     for k, v in state.items()}
            model.load_state_dict(state, strict=True)
        elif kind == "v3_int8":
            qengine = "onednn" if "onednn" in torch.backends.quantized.supported_engines else "qnnpack"
            torch.backends.quantized.engine = qengine
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def predict_from_visual(model, kind, visual_features, ids, mask):
    """Run each source model's original downstream forward path."""
    if kind == "cnn_lstm":
        embedded = model.embedding(ids)
        text, _ = model.text_encoder(embedded)
    elif kind == "cnn_transformer":
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        embedded = model.embedding(ids) + model.position_embedding(positions)
        text = model.text_encoder(embedded, src_key_padding_mask=(mask == 0))
    else:
        text = model.text_encoder(input_ids=ids, attention_mask=mask).hidden_states[22]
    fused = model.fusion(visual_features, text, mask)
    return model.grounding_head(fused["fused_visual_tokens"], fused["spatial_shapes"])["bbox"]


def summarize_ious(values, visual_seconds, head_seconds, wall_seconds):
    arr = np.asarray(values, dtype=np.float64)
    n = max(1, len(arr))
    return {
        "samples": len(arr), "mean_iou": float(arr.mean()),
        "grounding_accuracy_iou50": float((arr >= .50).mean()),
        "grounding_accuracy_iou75": float((arr >= .75).mean()),
        "median_iou": float(np.median(arr)),
        "visual_feature_extraction_ms_per_sample": visual_seconds*1000/n,
        "downstream_inference_ms_per_sample": head_seconds*1000/n,
        "inference_ms_per_sample": (visual_seconds+head_seconds)*1000/n,
        "evaluation_wall_seconds": wall_seconds,
    }


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(root/"data/processed/refcoco_records.json"))
    ap.add_argument("--instances", default=str(root/"data/annotations/instances.json"))
    ap.add_argument("--images", default="/content/InstanceVG_data/train2014")
    ap.add_argument("--output", default=str(root/"results/original_checkpoint_evaluation.csv"))
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=[x[0] for x in SPECS], choices=[x[0] for x in SPECS])
    ap.add_argument("--progress-every", type=int, default=500)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "cuda", torch.cuda.is_available(), flush=True)
    tok = AutoTokenizer.from_pretrained("google/mobilebert-uncased")
    rows = []
    models = {}
    for name, architecture, relpath, kind in SPECS:
        if name not in a.models:
            continue
        checkpoint = root/relpath
        if not checkpoint.exists():
            print(f"skip {name}: checkpoint missing at {checkpoint}", flush=True)
            continue
        print(f"\nLoading {name} from {checkpoint}", flush=True)
        models[name] = build_model(kind, checkpoint, device)
    # The FP32 CNN-LSTM, CNN-Transformer, v3 and v3-INT8 checkpoints have
    # byte-identical frozen visual weights. Share one MobileNet module and
    # cache its feature maps once per test batch for all four downstream heads.
    shared_visual = models.get("cnn_lstm").visual_encoder if "cnn_lstm" in models else None
    if shared_visual is not None:
        for name in ("cnn_transformer", "instancevg_v3_fp32", "instancevg_v3_int8"):
            if name in models:
                models[name].visual_encoder = shared_visual
    kind_by_name = {x[0]: x[3] for x in SPECS}
    arch_by_name = {x[0]: x[1] for x in SPECS}
    path_by_name = {x[0]: root/x[2] for x in SPECS}
    for split in ("testA", "testB"):
        dataset = CleanRefCOCOTest(a.records, a.instances, a.images, split, tok)
        loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=False,
                            num_workers=a.workers, pin_memory=device.type == "cuda")
        print(f"\n{split}: {len(dataset)} deduplicated official records; sharing frozen visual features across checkpoints", flush=True)
        values = {name: [] for name in models}
        visual_seconds = {name: 0.0 for name in models}
        head_seconds = {name: 0.0 for name in models}
        wall_start = time.perf_counter()
        with torch.inference_mode():
            for batch_index, batch in enumerate(loader, 1):
                images = batch["image"].to(device)
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                target = batch["bbox"].to(device)
                before = time.perf_counter()
                shared_map = shared_visual(images) if shared_visual is not None else None
                if device.type == "cuda": torch.cuda.synchronize(device)
                shared_elapsed = time.perf_counter()-before
                for name, model in models.items():
                    visual = shared_map
                    if name == "instancevg_v3_fp16":
                        v0=time.perf_counter();visual=model.visual_encoder(images)
                        if device.type == "cuda": torch.cuda.synchronize(device)
                        visual_seconds[name] += time.perf_counter()-v0
                    else:
                        visual_seconds[name] += shared_elapsed
                    h0=time.perf_counter()
                    pred=predict_from_visual(model,kind_by_name[name],visual,ids,mask)
                    if device.type == "cuda": torch.cuda.synchronize(device)
                    head_seconds[name] += time.perf_counter()-h0
                    values[name].extend(box_iou(pred,target).cpu().tolist())
                if batch_index % a.progress_every == 0:
                    print(f"  evaluated {min(batch_index*a.batch_size,len(dataset))}/{len(dataset)}",flush=True)
        wall=time.perf_counter()-wall_start
        for name, model in models.items():
            metrics=summarize_ious(values[name],visual_seconds[name],head_seconds[name],wall)
            row={"checkpoint":name,"architecture":arch_by_name[name],"split":split,
                 "task":"direct-box regression; candidate accuracy not defined",
                 "checkpoint_size_mb":path_by_name[name].stat().st_size/1e6,**metrics}
            rows.append(row)
            print(json.dumps(row),flush=True)
        out = Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
        with out.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {len(rows)} split results to {out}")


if __name__ == "__main__":
    main()
