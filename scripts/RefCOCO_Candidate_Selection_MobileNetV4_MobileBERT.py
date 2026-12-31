"""
RefCOCO referring-expression comprehension by CANDIDATE SELECTION
MobileNetV4 (frozen) + MobileBERT (frozen) + small trainable fusion network
-------------------------------------------------------------------------
PROTOCOL (state this clearly in the paper):
  For every expression, the candidates are ALL ground-truth COCO object boxes
  (from instances.json) of that image. The model scores each candidate against
  the sentence and picks one. A prediction is correct only if it picks the
  referred object. This is the "ground-truth proposals" setting, NOT free box
  regression, and it is easier than predicting a box from scratch. Do not compare
  its numbers with box-regression IoU results as if they were the same task.

  Candidate category labels come from the annotations. Set USE_CATEGORY = False to
  run the stricter ablation without them, and report both if you can.

Everything expensive (crop features, image features, text features) is computed
ONCE and cached in the feature_cache folder. Training then runs on cached features.

Precision / recall / F1:
  * micro (headline) values equal accuracy, because there is one prediction per
    expression;
  * macro values (averaged over object categories) are also printed and can differ.

No target score is assumed. Report only the printed outputs.

Dependencies:  pip install torch torchvision transformers timm pandas numpy pillow
Run:           python RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT.py
"""

import os
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import transforms
from transformers import AutoTokenizer, AutoModel
import timm

# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------
DATASET_DIR = Path(os.environ.get("EIVG_DATASET_DIR",
    r"C:\Users\pc\OneDrive\Desktop\Efficient_InstanceVG\Dataset"))
DATA_JSON = DATASET_DIR / "refcoco_records.json"
IMAGE_SEARCH_ROOT = Path(os.environ.get("EIVG_IMAGE_DIR", str(DATASET_DIR / "train2014")))
INSTANCES_JSON = None          # None = search for instances.json under DATASET_DIR
CACHE_DIR = Path(os.environ.get("EIVG_CACHE_DIR", str(DATASET_DIR / "feature_cache")))
QUICK = os.environ.get("EIVG_QUICK") == "1"     # small smoke test: 3 epochs on a small subset
CACHE_SUFFIX = "_quick" if QUICK else ""
RESULTS_CSV = DATASET_DIR / "CandidateSelection_results.csv"   # tip: rename per model, or edit the names below
HISTORY_CSV = DATASET_DIR / "CandidateSelection_history.csv"
PREDICTIONS_CSV = DATASET_DIR / "CandidateSelection_val_predictions.csv"
OUTPUT_MODEL = DATASET_DIR / "CandidateSelection_best.pth"

# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------
USE_CATEGORY = True            # False = ablation without candidate category labels
CROP_SIZE = 160                # each candidate crop and the whole image -> 160 x 160
MAX_TEXT_LENGTH = 16            # RefCOCO expressions are short
TRAIN_BATCH = 64
EPOCHS = 30
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-2
PATIENCE = 8
DEV_FRACTION = 0.08            # share of training IMAGES held out to choose the epoch
SEED = 42

TEXT_MODEL_NAME = "google/mobilebert-uncased"
VISION_MODEL_NAME = "mobilenetv4_conv_small.e2400_r224_in1k"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ImageFile.LOAD_TRUNCATED_IMAGES = True
SPLITS = ("train", "val", "testA", "testB")
GEOM_DIM = 17

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))


# ------------------------- PURE DATA FUNCTIONS -----------------------

def _rank01(values):
    n = len(values)
    if n == 1:
        return np.array([0.5])
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return order / (n - 1.0)


def candidate_geometry(anns, W, H):
    """17 position/size features per candidate, incl. rank features for 'left/right/big'."""
    n = len(anns)
    b = np.array([a["bbox"] for a in anns], dtype=np.float64)
    x1, y1 = b[:, 0] / W, b[:, 1] / H
    x2, y2 = (b[:, 0] + b[:, 2]) / W, (b[:, 1] + b[:, 3]) / H
    w, h = x2 - x1, y2 - y1
    area, cx, cy = w * h, (x1 + x2) / 2, (y1 + y2) / 2
    cats = np.array([a["category_id"] for a in anns])
    feats = np.zeros((n, GEOM_DIM))
    feats[:, 0:9] = np.stack([x1, y1, x2, y2, w, h, area, cx, cy], axis=1)
    feats[:, 9], feats[:, 10], feats[:, 11] = _rank01(cx), _rank01(cy), _rank01(area)
    for c in np.unique(cats):
        m = np.flatnonzero(cats == c)
        feats[m, 12], feats[m, 13], feats[m, 14] = _rank01(cx[m]), _rank01(cy[m]), _rank01(area[m])
        feats[m, 15] = np.log1p(len(m))
    feats[:, 16] = np.log1p(n)
    return feats.astype(np.float32)


def build_rows(records, anns_by_img, image_index):
    """Usable expressions per split. The target object must be among the candidates."""
    rows = {s: [] for s in SPLITS}
    skipped = defaultdict(int)
    cand_ids = {}
    for rec in records:
        split = str(rec.get("split", ""))
        if split not in rows:
            continue
        name = str(rec.get("image_file", "")).strip()
        path = image_index.get(name.lower())
        if path is None:
            skipped[(split, "missing image")] += 1
            continue
        expression = str(rec.get("expression", "")).strip()
        if not expression:
            skipped[(split, "empty text")] += 1
            continue
        image_id = rec.get("image_id")
        if image_id not in anns_by_img:
            skipped[(split, "no candidates")] += 1
            continue
        if image_id not in cand_ids:
            cand_ids[image_id] = {a["id"] for a in anns_by_img[image_id]}
        if rec.get("annotation_id") not in cand_ids[image_id]:
            skipped[(split, "target not in candidates")] += 1
            continue
        rows[split].append({
            "image_id": image_id, "image_key": name.lower(), "image_path": path,
            "expression": expression, "ann_id": rec["annotation_id"],
            "category_id": rec.get("category_id"),
        })
    for s in SPLITS:
        extra = {k[1]: v for k, v in skipped.items() if k[0] == s}
        print(f"{s:>6}: usable={len(rows[s]):,} | skipped={extra}")
    return rows


def macro_prf(target_cat, pred_cat, correct):
    """Macro precision/recall/F1 over object categories (percent)."""
    P, R, F1 = [], [], []
    for c in np.unique(target_cat):
        tp = float(np.sum(correct & (target_cat == c)))
        n_t = float(np.sum(target_cat == c))
        n_p = float(np.sum(pred_cat == c))
        p = tp / n_p if n_p else 0.0
        r = tp / n_t if n_t else 0.0
        P.append(p)
        R.append(r)
        F1.append(2 * p * r / (p + r) if (p + r) else 0.0)
    return 100 * float(np.mean(P)), 100 * float(np.mean(R)), 100 * float(np.mean(F1))


def _tag(name):
    """File-name-safe model tag, so caches of different backbones never get mixed up."""
    return "".join(c if c.isalnum() else "_" for c in str(name))


# ---------------------------- IMAGE INDEX ----------------------------

def build_image_index(root: Path):
    if not root.is_dir():
        raise FileNotFoundError(f"Image folder not found: {root}")
    print(f"Indexing images under: {root}")
    index = {}
    for current_root, _, filenames in os.walk(root):
        for filename in filenames:
            if Path(filename).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                index.setdefault(filename.lower(), Path(current_root) / filename)
    print(f"Unique image filenames indexed: {len(index):,}")
    if not index:
        raise RuntimeError("No image files found.")
    return index


def find_instances_json():
    if INSTANCES_JSON is not None and Path(INSTANCES_JSON).is_file():
        return Path(INSTANCES_JSON)
    for current_root, _, filenames in os.walk(DATASET_DIR):
        if "instances.json" in filenames:
            return Path(current_root) / "instances.json"
    raise FileNotFoundError("instances.json not found under DATASET_DIR "
                            "(expected Dataset/refcoco/refcoco/instances.json).")


# --------------------------- FEATURE CACHING -------------------------

@torch.no_grad()
def cache_visual_features(image_ids, image_paths, bboxes_per_image):
    """Pooled MobileNetV4 vector for every candidate crop and for every whole image."""
    n_cands = sum(len(b) for b in bboxes_per_image)
    cache_file = CACHE_DIR / f"cand_feats_bf16_{_tag(VISION_MODEL_NAME)}_{CROP_SIZE}{CACHE_SUFFIX}.pt"
    if cache_file.is_file():
        blob = torch.load(cache_file, map_location="cpu")
        if blob["keys"] == image_ids and blob["crop"].shape[0] == n_cands:
            print(f"Loaded cached visual features: crops {tuple(blob['crop'].shape)}")
            return blob
        print("Visual cache does not match the current data; rebuilding it.")

    print(f"Extracting visual features once: {len(image_ids):,} images, {n_cands:,} candidate crops ...")
    model = timm.create_model(VISION_MODEL_NAME, pretrained=True, num_classes=0).to(DEVICE).eval()
    visual_params = sum(p.numel() for p in model.parameters())
    dim = model(torch.zeros(1, 3, CROP_SIZE, CROP_SIZE, device=DEVICE)).shape[1]  # real output size
    cfg = getattr(model, "pretrained_cfg", None) or {}
    mean = tuple(cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(cfg.get("std", (0.229, 0.224, 0.225)))
    tfm = transforms.Compose([
        transforms.Resize((CROP_SIZE, CROP_SIZE)), transforms.ToTensor(),
        transforms.Normalize(mean, std)])
    crop_feats = torch.zeros((n_cands, dim), dtype=torch.bfloat16)
    ctx_feats = torch.zeros((len(image_ids), dim), dtype=torch.bfloat16)

    buf_t, buf_dest = [], []

    def flush():
        if not buf_t:
            return
        out = model(torch.stack(buf_t).to(DEVICE)).cpu().to(torch.bfloat16)
        for vec, (kind, k) in zip(out, buf_dest):
            (ctx_feats if kind == "ctx" else crop_feats)[k] = vec
        buf_t.clear()
        buf_dest.clear()

    start, g = time.time(), 0
    for i, (path, boxes) in enumerate(zip(image_paths, bboxes_per_image)):
        with Image.open(path) as im:
            im = im.convert("RGB")
        W, H = im.size
        buf_t.append(tfm(im))
        buf_dest.append(("ctx", i))
        for (x, y, w, h) in boxes:
            l, t = max(0.0, x - 0.1 * w), max(0.0, y - 0.1 * h)
            r, b = min(float(W), x + 1.1 * w), min(float(H), y + 1.1 * h)
            r, b = max(r, l + 4.0), max(b, t + 4.0)
            buf_t.append(tfm(im.crop((int(l), int(t), int(math.ceil(r)), int(math.ceil(b))))))
            buf_dest.append(("crop", g))
            g += 1
        if len(buf_t) >= 128:
            flush()
        if (i + 1) % 200 == 0 or i + 1 == len(image_ids):
            eta = (time.time() - start) / (i + 1) * (len(image_ids) - i - 1) / 60
            print(f"  images {i + 1:,}/{len(image_ids):,} | about {eta:.1f} min left", flush=True)
    flush()
    del model
    blob = {"keys": image_ids, "crop": crop_feats, "ctx": ctx_feats, "visual_params": visual_params}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(blob, cache_file)
    return blob


@torch.no_grad()
def cache_text_features(expressions):
    cache_file = CACHE_DIR / f"text_feats_bf16_{_tag(TEXT_MODEL_NAME)}_{MAX_TEXT_LENGTH}{CACHE_SUFFIX}.pt"
    if cache_file.is_file():
        blob = torch.load(cache_file, map_location="cpu")
        if blob["keys"] == expressions:
            print(f"Loaded cached text features: {tuple(blob['feats'].shape)}")
            return blob
        print("Text cache does not match the current expressions; rebuilding it.")

    print(f"Extracting text features once for {len(expressions):,} unique expressions ...")
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    text = AutoModel.from_pretrained(TEXT_MODEL_NAME).to(DEVICE).eval()
    text_params = sum(p.numel() for p in text.parameters())
    feats = None
    masks = torch.zeros((len(expressions), MAX_TEXT_LENGTH), dtype=torch.bool)
    bs, start = 64, time.time()
    total = math.ceil(len(expressions) / bs)
    for b, begin in enumerate(range(0, len(expressions), bs)):
        chunk = expressions[begin:begin + bs]
        enc = tokenizer(chunk, max_length=MAX_TEXT_LENGTH, padding="max_length",
                        truncation=True, return_tensors="pt")
        out = text(input_ids=enc["input_ids"].to(DEVICE),
                   attention_mask=enc["attention_mask"].to(DEVICE)).last_hidden_state.cpu().to(torch.bfloat16)
        if feats is None:
            feats = torch.zeros((len(expressions),) + tuple(out.shape[1:]), dtype=torch.bfloat16)
        feats[begin:begin + len(chunk)] = out
        masks[begin:begin + len(chunk)] = enc["attention_mask"].bool()
        if (b + 1) % 100 == 0 or b + 1 == total:
            eta = (time.time() - start) / (b + 1) * (total - b - 1) / 60
            print(f"  expressions {min(begin + len(chunk), len(expressions)):,}/{len(expressions):,} "
                  f"| about {eta:.1f} min left", flush=True)
    del text
    blob = {"keys": expressions, "feats": feats, "masks": masks, "text_params": text_params}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(blob, cache_file)
    return blob


# ------------------------------- MODEL -------------------------------

class CandidateSelector(nn.Module):
    """Scores every candidate object against the expression (softmax over candidates)."""

    def __init__(self, vis_dim, text_dim, hidden=256, n_categories=92):
        super().__init__()
        self.crop_in_norm = nn.LayerNorm(vis_dim)
        self.ctx_in_norm = nn.LayerNorm(vis_dim)
        self.text_in_norm = nn.LayerNorm(text_dim)
        self.crop_proj = nn.Linear(vis_dim, hidden)
        self.ctx_proj = nn.Linear(vis_dim, hidden)
        self.geom_mlp = nn.Sequential(nn.Linear(GEOM_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.cat_emb = nn.Embedding(n_categories, hidden)
        self.cand_norm = nn.LayerNorm(hidden)
        self.text_proj = nn.Linear(text_dim, hidden)
        self.text_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(0.1)
        self.cross = nn.MultiheadAttention(hidden, num_heads=8, batch_first=True, dropout=0.1)
        self.cross_norm = nn.LayerNorm(hidden)
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=8, dim_feedforward=512,
                                           dropout=0.1, batch_first=True, norm_first=True)
        self.cand_encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.scorer = nn.Sequential(nn.Linear(hidden * 3, 256), nn.ReLU(),
                                    nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, crop, ctx, geom, cat, valid, text, text_mask):
        crop, ctx, text = self.crop_in_norm(crop), self.ctx_in_norm(ctx), self.text_in_norm(text)
        cand = (self.crop_proj(crop) + self.geom_mlp(geom) + self.cat_emb(cat)
                + self.ctx_proj(ctx).unsqueeze(1))
        cand = self.drop(self.cand_norm(cand))
        t = self.text_norm(self.text_proj(text))
        att, _ = self.cross(query=cand, key=t, value=t, key_padding_mask=~text_mask, need_weights=False)
        cand = self.cross_norm(cand + att)
        # candidates compare themselves with each other (e.g. "the left one", "bigger")
        cand = self.cand_encoder(cand, src_key_padding_mask=~valid)
        m = text_mask.unsqueeze(-1).to(t.dtype)
        tv = ((t * m).sum(1) / m.sum(1).clamp(min=1.0)).unsqueeze(1).expand_as(cand)
        logits = self.scorer(torch.cat((cand, tv, cand * tv), dim=-1)).squeeze(-1)
        return logits.masked_fill(~valid, -1e4)


# --------------------------- BATCHING / EVAL -------------------------

class Data:
    """All cached tensors plus the candidate table."""

    def __init__(self, vis, txt, geom, cand_cat, img_cands):
        self.crop, self.ctx = vis["crop"], vis["ctx"]
        self.text, self.tmask = txt["feats"], txt["masks"]
        self.geom, self.cand_cat = geom, cand_cat
        self.img_cands = img_cands          # list[LongTensor] of global candidate ids per image


def make_split(rows, image_map, text_map, global_of_ann, img_cands):
    img_pos = [image_map[r["image_id"]] for r in rows]
    target_pos = []
    for r, p in zip(rows, img_pos):
        target_pos.append(int((img_cands[p] == global_of_ann[r["ann_id"]]).nonzero()[0, 0]))
    return {
        "rows": rows,
        "img_pos": torch.tensor(img_pos, dtype=torch.long),
        "txt_idx": torch.tensor([text_map[r["expression"].lower()] for r in rows], dtype=torch.long),
        "target_pos": torch.tensor(target_pos, dtype=torch.long),
    }


def make_batch(split, idx, d: Data):
    idx = idx.tolist()
    pos = split["img_pos"][idx]
    lists = [d.img_cands[int(p)] for p in pos]
    cmax = max(len(l) for l in lists)
    B = len(idx)
    cand_idx = torch.zeros((B, cmax), dtype=torch.long)
    valid = torch.zeros((B, cmax), dtype=torch.bool)
    for b, l in enumerate(lists):
        cand_idx[b, :len(l)] = l
        valid[b, :len(l)] = True
    cat = d.cand_cat[cand_idx] if USE_CATEGORY else torch.zeros((B, cmax), dtype=torch.long)
    txt_idx = split["txt_idx"][idx]
    return (d.crop[cand_idx].float().to(DEVICE), d.ctx[pos].float().to(DEVICE),
            d.geom[cand_idx].to(DEVICE), cat.to(DEVICE), valid.to(DEVICE),
            d.text[txt_idx].float().to(DEVICE), d.tmask[txt_idx].to(DEVICE),
            split["target_pos"][idx].to(DEVICE))


@torch.no_grad()
def predict(model, split, d, batch=128):
    model.eval()
    preds = []
    n = len(split["rows"])
    for begin in range(0, n, batch):
        idx = torch.arange(begin, min(begin + batch, n))
        *inputs, _ = make_batch(split, idx, d)
        preds.append(model(*inputs).argmax(dim=1).cpu())
    return torch.cat(preds)


def evaluate(model, split, d, global_cat):
    pred_pos = predict(model, split, d)
    correct = (pred_pos == split["target_pos"]).numpy()
    target_cat = np.array([r["category_id"] for r in split["rows"]])
    pred_global = torch.stack([d.img_cands[int(p)][int(q)]
                               for p, q in zip(split["img_pos"], pred_pos)])
    pred_cat = global_cat[pred_global.numpy()]
    mp, mr, mf = macro_prf(target_cat, pred_cat, correct.astype(bool))
    acc = 100.0 * float(correct.mean())
    return {"Samples": int(len(correct)), "Accuracy (%)": round(acc, 2),
            "Micro precision (%)": round(acc, 2), "Micro recall (%)": round(acc, 2),
            "Micro F1 (%)": round(acc, 2), "Macro precision (%)": round(mp, 2),
            "Macro recall (%)": round(mr, 2), "Macro F1 (%)": round(mf, 2)}, correct, pred_global


def main():
    global RESULTS_CSV, HISTORY_CSV, PREDICTIONS_CSV, OUTPUT_MODEL, EPOCHS
    run_tag = f"{_tag(VISION_MODEL_NAME).split('_')[0]}__{_tag(TEXT_MODEL_NAME).split('_')[-1]}" \
              f"__cat{int(USE_CATEGORY)}{CACHE_SUFFIX}"
    RESULTS_CSV = DATASET_DIR / f"CandidateSelection_results_{run_tag}.csv"
    HISTORY_CSV = DATASET_DIR / f"CandidateSelection_history_{run_tag}.csv"
    PREDICTIONS_CSV = DATASET_DIR / f"CandidateSelection_val_predictions_{run_tag}.csv"
    OUTPUT_MODEL = DATASET_DIR / f"CandidateSelection_best_{run_tag}.pth"
    print("=" * 72)
    print("CANDIDATE-SELECTION REC: " + VISION_MODEL_NAME + " + " + TEXT_MODEL_NAME)
    print("=" * 72)
    print("Device:", DEVICE, "| use candidate categories:", USE_CATEGORY)

    with DATA_JSON.open("r", encoding="utf-8") as f:
        records = json.load(f)
    inst_path = find_instances_json()
    print("instances.json:", inst_path)
    with inst_path.open("r", encoding="utf-8") as f:
        inst = json.load(f)
    anns_by_img = defaultdict(list)
    for a in inst["annotations"]:
        anns_by_img[a["image_id"]].append(
            {"id": a["id"], "bbox": a["bbox"], "category_id": a["category_id"]})
    del inst

    image_index = build_image_index(IMAGE_SEARCH_ROOT)
    rows = build_rows(records, anns_by_img, image_index)
    if not rows["train"] or not rows["val"]:
        raise RuntimeError("No usable train/val rows. Check paths and image folder.")
    if QUICK:
        print("QUICK TEST MODE: small subset, 3 epochs. Results are NOT for the paper.")
        EPOCHS = 3
        rows["train"] = rows["train"][:3000]
        for s_ in ("val", "testA", "testB"):
            rows[s_] = rows[s_][:500]

    # ---- candidate table for every image that has at least one usable row ----
    path_of = {}
    for s in SPLITS:
        for r in rows[s]:
            path_of.setdefault(r["image_id"], r["image_path"])
    image_ids = sorted(path_of)
    image_map = {i: k for k, i in enumerate(image_ids)}
    img_cands, bboxes_per_image, geom_parts, cat_parts = [], [], [], []
    global_of_ann, g = {}, 0
    for i in image_ids:
        anns = sorted(anns_by_img[i], key=lambda a: a["id"])
        with Image.open(path_of[i]) as im:
            W, H = im.size
        geom_parts.append(candidate_geometry(anns, W, H))
        cat_parts.extend(a["category_id"] for a in anns)
        bboxes_per_image.append([a["bbox"] for a in anns])
        ids = list(range(g, g + len(anns)))
        for a, gid in zip(anns, ids):
            global_of_ann[a["id"]] = gid
        img_cands.append(torch.tensor(ids, dtype=torch.long))
        g += len(anns)
    geom = torch.from_numpy(np.concatenate(geom_parts, axis=0))
    cand_cat = torch.tensor(cat_parts, dtype=torch.long)
    global_cat = np.array(cat_parts)
    sizes = np.array([len(c) for c in img_cands])
    print(f"Images: {len(image_ids):,} | candidates: {g:,} | per image: mean {sizes.mean():.1f}, "
          f"max {sizes.max()}")

    # ---- hold out training IMAGES to choose the best epoch ----
    train_images = sorted({r["image_id"] for r in rows["train"]})
    random.Random(SEED).shuffle(train_images)
    dev_images = set(train_images[:max(1, int(len(train_images) * DEV_FRACTION))])
    dev_rows = [r for r in rows["train"] if r["image_id"] in dev_images]
    train_rows = [r for r in rows["train"] if r["image_id"] not in dev_images]
    print(f"Training: {len(train_rows):,} | dev: {len(dev_rows):,} | val: {len(rows['val']):,} | "
          f"testA: {len(rows['testA']):,} | testB: {len(rows['testB']):,}")

    # ---- one-time feature extraction ----
    vis = cache_visual_features(image_ids, [path_of[i] for i in image_ids], bboxes_per_image)
    expressions = sorted({r["expression"].lower() for s in SPLITS for r in rows[s]})
    txt = cache_text_features(expressions)
    text_map = {k: i for i, k in enumerate(expressions)}
    for name, t in (("crop features", vis["crop"]), ("image features", vis["ctx"]),
                    ("text features", txt["feats"]), ("geometry", geom)):
        print(f"  checking {name} ...", flush=True)
        ok = bool(torch.isfinite(t).all()) if t.is_floating_point() else True
        bad = 0 if ok else int((~torch.isfinite(t)).sum())
        print(f"  check {name}: shape {tuple(t.shape)} | non-finite values: {bad}", flush=True)
        if bad:
            t.nan_to_num_(nan=0.0, posinf=1e4, neginf=-1e4)
            print(f"    -> replaced {bad} non-finite values in {name}")
    d = Data(vis, txt, geom, cand_cat, img_cands)

    train = make_split(train_rows, image_map, text_map, global_of_ann, img_cands)
    dev = make_split(dev_rows, image_map, text_map, global_of_ann, img_cands)
    evals = {s: make_split(rows[s], image_map, text_map, global_of_ann, img_cands)
             for s in ("val", "testA", "testB") if rows[s]}

    # ---- random-guess baseline ----
    for s, sp in evals.items():
        chance = 100.0 * float(np.mean([1.0 / len(img_cands[int(p)]) for p in sp["img_pos"]]))
        print(f"RANDOM-GUESS BASELINE ({s}): {chance:.2f}%")

    model = CandidateSelector(vis["crop"].shape[1], txt["feats"].shape[2]).to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = trainable + int(vis["visual_params"]) + int(txt["text_params"])
    print(f"Trainable parameters: {trainable:,} | total incl. frozen backbones: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    n_train = len(train["rows"])
    steps_per_epoch = math.ceil(n_train / TRAIN_BATCH)
    total_steps = EPOCHS * steps_per_epoch
    warmup = max(1, min(300, total_steps // 10))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_dev, best_epoch, best_state, stale, history = -1.0, 0, None, 0, []
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n_train)
        running = 0.0
        for begin in range(0, n_train, TRAIN_BATCH):
            *inputs, target = make_batch(train, perm[begin:begin + TRAIN_BATCH], d)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(*inputs), target)
            if not torch.isfinite(loss):
                print("DEBUG non-finite loss. Non-finite inputs in this batch:",
                      {n: int((~torch.isfinite(x)).sum()) for n, x in
                       zip(("crop", "ctx", "geom", "cat", "valid", "text", "tmask"), inputs)
                       if x.is_floating_point()})
                raise RuntimeError(f"Non-finite loss at epoch {epoch}; stop and report this.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.detach().cpu())
        dev_metrics, _, _ = evaluate(model, dev, d, global_cat)
        row = {"epoch": epoch, "train_loss": round(running / steps_per_epoch, 5),
               "dev accuracy (%)": dev_metrics["Accuracy (%)"]}
        history.append(row)
        print(f"Epoch {epoch:02d}/{EPOCHS} | loss={row['train_loss']:.4f} | "
              f"dev accuracy={row['dev accuracy (%)']:.2f}% | {(time.time() - start) / 60:.1f} min",
              flush=True)
        if row["dev accuracy (%)"] > best_dev:
            best_dev, best_epoch, stale = row["dev accuracy (%)"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model_state_dict": best_state, "epoch": epoch, "dev_accuracy": best_dev},
                       OUTPUT_MODEL)
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"No dev improvement for {PATIENCE} epochs; stopping early.")
                break

    # ---- final evaluation: official val / testA / testB, once ----
    model.load_state_dict(best_state)
    result_rows, val_correct, val_pred_global = [], None, None
    for s, sp in evals.items():
        metrics, correct, pred_global = evaluate(model, sp, d, global_cat)
        result_rows.append({"Split": s, **metrics, "Best epoch": best_epoch,
                            "Training samples": n_train, "Use category": USE_CATEGORY,
                            "Trainable parameters": trainable, "Total parameters": total_params,
                            "Training time (min)": round((time.time() - start) / 60, 2)})
        if s == "val":
            val_correct, val_pred_global = correct, pred_global
    pd.DataFrame(result_rows).to_csv(RESULTS_CSV, index=False)
    pd.DataFrame(history).to_csv(HISTORY_CSV, index=False)
    inv = {v: k for k, v in global_of_ann.items()}
    pd.DataFrame([{
        "image_file": r["image_key"], "expression": r["expression"],
        "true_annotation_id": r["ann_id"], "predicted_annotation_id": inv[int(val_pred_global[i])],
        "correct": int(val_correct[i])} for i, r in enumerate(evals["val"]["rows"])
    ]).to_csv(PREDICTIONS_CSV, index=False)

    print("\n" + "=" * 72)
    print("FINAL RESULTS (candidate selection with ground-truth boxes) - REPORT THESE")
    print("=" * 72)
    print(pd.DataFrame(result_rows).drop(columns=["Training samples", "Trainable parameters",
                                                   "Total parameters"]).to_string(index=False))
    print("\nSaved:", RESULTS_CSV)
    print("Micro precision/recall/F1 equal accuracy (one prediction per expression).")
    print("Macro values average over object categories and can be lower or higher.")


if __name__ == "__main__":
    main()
