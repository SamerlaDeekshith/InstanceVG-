"""Disk-backed caches for deterministic frozen-vision feature maps."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .models import VisualBackbone


class UniqueImageDataset(Dataset):
    def __init__(self, rows, image_dir):
        self.rows = rows
        self.image_dir = Path(image_dir)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image_id, filename = self.rows[i]
        with Image.open(self.image_dir/filename) as opened:
            image = self.transform(opened.convert("RGB"))
        return int(image_id), image


def _signature(visual, weights):
    if weights and Path(weights).is_file():
        h = hashlib.sha256()
        with Path(weights).open("rb") as f:
            for block in iter(lambda: f.read(8*1024*1024), b""):
                h.update(block)
        weight_id = h.hexdigest()
    else:
        defaults = {
            "resnet18":"resnet18.a1_in1k",
            "efficientnet_b0":"efficientnet_b0.ra_in1k",
            "mobilenet_v4":"mobilenetv4_conv_small.e1200_r224_in1k",
            "yolo26":"yolo26n.pt",
        }
        weight_id = str(weights or defaults[visual])
    try: library_version=importlib.metadata.version("ultralytics" if visual=="yolo26" else "timm")
    except importlib.metadata.PackageNotFoundError: library_version="unknown"
    digest = hashlib.sha256((visual+"|"+weight_id+"|"+library_version+"|resize224-imagenet-v1").encode()).hexdigest()[:16]
    return digest, weight_id


def prepare_feature_cache(records_path, image_dir, cache_root, visual, weights=None,
                          batch_size=16, workers=0, device=None):
    """Create/reuse FP16 final spatial maps for every unique RefCOCO image.

    Cache content has no labels or split-dependent fit. PCA is still fitted
    separately using train-only rows after the cache is read.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = json.loads(Path(records_path).read_text(encoding="utf-8"))
    image_map = {}
    for row in records:
        image_map.setdefault(int(row["image_id"]), row["image_file"])
    images = sorted(image_map.items())
    digest, weight_id = _signature(visual, weights)
    cache = Path(cache_root)/f"{visual}_{digest}"
    meta_path, feature_path, index_path = cache/"metadata.json", cache/"features.npy", cache/"image_index.json"
    if meta_path.is_file() and feature_path.is_file() and index_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("complete") and meta.get("image_ids") == [i for i, _ in images]:
            return cache, float(meta.get("build_seconds", 0.0)), True
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True)
    start = time.perf_counter()
    dataset = UniqueImageDataset(images, image_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    backbone = VisualBackbone(visual, weights).to(device).eval()
    mmap = None
    shape = None
    row = 0
    ids = []
    with torch.inference_mode():
        for image_ids, batch in loader:
            batch = batch.to(device, non_blocking=device.type == "cuda")
            feature = backbone(batch).detach().to("cpu", dtype=torch.float16).numpy()
            if mmap is None:
                shape = tuple(feature.shape[1:])
                mmap = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float16,
                                                  shape=(len(dataset), *shape))
            n = feature.shape[0]
            mmap[row:row+n] = feature
            ids.extend(int(x) for x in image_ids)
            row += n
            if row % max(batch_size*100, batch_size) == 0:
                print(f"feature cache {visual}: {row}/{len(dataset)} images", flush=True)
    if mmap is None or row != len(dataset):
        raise RuntimeError(f"Incomplete visual cache for {visual}: {row}/{len(dataset)} images")
    mmap.flush()
    mmap._mmap.close()
    del mmap, backbone
    elapsed = time.perf_counter()-start
    meta = {"complete":True,"schema":1,"visual":visual,"weights":weight_id,
            "image_ids":ids,"feature_shape":list(shape),"dtype":"float16",
            "preprocessing":"RGB resize 224x224; ImageNet normalization; no color jitter",
            "build_seconds":elapsed}
    index = {str(image_id):i for i,image_id in enumerate(ids)}
    index_path.write_text(json.dumps(index),encoding="utf-8")
    meta_path.write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"cached {visual}: {len(ids)} images, {shape}, {elapsed/60:.1f} min at {cache}",flush=True)
    return cache, elapsed, False
