"""
Fine-tune the VISION backbone on RefCOCO (candidate selection)
---------------------------------------------------------------
Your earlier runs kept the image network frozen (ImageNet features only). Here the
backbone is trained too, starting from (a) the pretrained backbone and (b) the head you
already trained, so step 0 reproduces your frozen result and training can only move on
from there.

How it stays fast: every training step takes a few IMAGES, runs all of their candidate
crops through the backbone once, and trains on ALL expressions of those images (about 5.6
per image) with that shared computation. The text side stays frozen and cached
(MobileBERT / DistilBERT features) or is the BiGRU, exactly as in the earlier runs.

Needs a GPU. The COCO train2014 images are needed once, to build a local crop cache
(about 15 GB at 160 px, written to Colab's local disk, not to Drive).

Honest notes
  * Learning rates and epochs are UNTUNED guesses; the best epoch is chosen on the dev
    slice of the training images, never on val/testA/testB.
  * It may help, or may overfit and help very little. Only the printed results count.
  * Saves probabilities (FT_probs_<model>.npz) so fine-tuned models can be ensembled.

Colab (after installing timm/transformers, mounting Drive, and downloading train2014):
    %env EIVG_DATASET_DIR=/content/drive/MyDrive/Efficient_InstanceVG/Dataset
    %env EIVG_IMAGE_DIR=/content/train2014
    %cd /content/drive/MyDrive/Efficient_InstanceVG/Scripts
    !python RefCOCO_FineTune_Backbone.py --model resnet18_bigru --quick     # smoke test first
    !python RefCOCO_FineTune_Backbone.py --model resnet18_bigru
Models: resnet18_bigru | efficientnet_distilbert | mobilenetv4_bigru | mobilenetv4_mobilebert
Keep RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT.py and RefCOCO_Ensemble.py in the
same folder.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

import torch
from torch import nn
import torch.nn.functional as F
import timm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT as base
import RefCOCO_Ensemble as ens

ImageFile.LOAD_TRUNCATED_IMAGES = True
KEYS = {
    "resnet18_bigru": "ResNet-18 + BiGRU",
    "efficientnet_distilbert": "EfficientNet-B0 + DistilBERT",
    "mobilenetv4_bigru": "MobileNetV4 + BiGRU",
    "mobilenetv4_mobilebert": "MobileNetV4 + MobileBERT",
}
SEED = 42
DEV_FRACTION = 0.08


# ----------------------------------------------------------------------
# crop cache (uint8, written once to local disk)
# ----------------------------------------------------------------------
def crop_box(x, y, w, h, W, H):
    """Identical to the box logic used when the frozen features were extracted."""
    l, t = max(0.0, x - 0.1 * w), max(0.0, y - 0.1 * h)
    r, b = min(float(W), x + 1.1 * w), min(float(H), y + 1.1 * h)
    r, b = max(r, l + 4.0), max(b, t + 4.0)
    return (int(l), int(t), int(math.ceil(r)), int(math.ceil(b)))


def fill_image(job, size, crops_mm, ctx_mm):
    pos, path, boxes, start = job
    with Image.open(path) as im:
        im = im.convert("RGB")
    W, H = im.size
    ctx_mm[pos] = np.asarray(im.resize((size, size), Image.BILINEAR))
    for k, (x, y, w, h) in enumerate(boxes):
        crops_mm[start + k] = np.asarray(
            im.crop(crop_box(x, y, w, h, W, H)).resize((size, size), Image.BILINEAR))
    return pos


def build_crop_cache(cache_dir, size, jobs, n_cands, n_images, tag):
    """jobs: list of (image_position, path, boxes, first_global_candidate_id)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    crops_path = cache_dir / f"crops_{size}_{tag}.npy"
    ctx_path = cache_dir / f"ctx_{size}_{tag}.npy"
    meta_path = cache_dir / f"meta_{size}_{tag}.json"
    want = {"n_cands": n_cands, "n_images": n_images, "filled": sorted(j[0] for j in jobs)}
    if meta_path.is_file() and crops_path.is_file() and ctx_path.is_file():
        if json.loads(meta_path.read_text()) == want:
            print(f"Reusing crop cache: {crops_path}")
            return crops_path, ctx_path
    print(f"Building crop cache for {len(jobs):,} images "
          f"(about {n_cands * size * size * 3 / 1e9:.1f} GB on disk) ...", flush=True)
    crops_mm = np.lib.format.open_memmap(crops_path, mode="w+", dtype=np.uint8, shape=(n_cands, size, size, 3))
    ctx_mm = np.lib.format.open_memmap(ctx_path, mode="w+", dtype=np.uint8, shape=(n_images, size, size, 3))
    start, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=max(2, os.cpu_count() or 2)) as pool:
        futures = [pool.submit(fill_image, j, size, crops_mm, ctx_mm) for j in jobs]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 1000 == 0 or done == len(jobs):
                eta = (time.time() - start) / done * (len(jobs) - done) / 60
                print(f"  images {done:,}/{len(jobs):,} | about {eta:.1f} min left", flush=True)
    crops_mm.flush()
    ctx_mm.flush()
    del crops_mm, ctx_mm
    meta_path.write_text(json.dumps(want))
    return crops_path, ctx_path


# ----------------------------------------------------------------------
# data preparation (same candidate table as the earlier runs)
# ----------------------------------------------------------------------
def prepare(quick):
    with base.DATA_JSON.open("r", encoding="utf-8") as f:
        records = json.load(f)
    with base.find_instances_json().open("r", encoding="utf-8") as f:
        inst = json.load(f)
    image_meta = {im["id"]: (im["file_name"], im["width"], im["height"]) for im in inst["images"]}
    anns_by_img = defaultdict(list)
    for a in inst["annotations"]:
        anns_by_img[a["image_id"]].append({"id": a["id"], "bbox": a["bbox"], "category_id": a["category_id"]})
    del inst

    image_index = base.build_image_index(base.IMAGE_SEARCH_ROOT)
    rows = base.build_rows(records, anns_by_img, image_index)

    used_ids = sorted({r["image_id"] for s in base.SPLITS for r in rows[s]})
    image_map = {i: k for k, i in enumerate(used_ids)}
    img_cands, bboxes, geom_parts, cat_parts, global_of_ann, paths, g = [], [], [], [], {}, [], 0
    for i in used_ids:
        anns = sorted(anns_by_img[i], key=lambda a: a["id"])
        fname, W, H = image_meta[i]
        paths.append(image_index[fname.lower()])
        geom_parts.append(base.candidate_geometry(anns, W, H))
        cat_parts.extend(a["category_id"] for a in anns)
        bboxes.append([a["bbox"] for a in anns])
        ids = list(range(g, g + len(anns)))
        for a, gid in zip(anns, ids):
            global_of_ann[a["id"]] = gid
        img_cands.append(torch.tensor(ids, dtype=torch.long))
        g += len(anns)
    expressions = sorted({r["expression"].lower() for s in base.SPLITS for r in rows[s]})
    text_map = {k: i for i, k in enumerate(expressions)}

    if quick:
        rows["train"] = rows["train"][:3000]
        for s in ("val", "testA", "testB"):
            rows[s] = rows[s][:600]
    return {
        "records": records, "rows": rows, "used_ids": used_ids, "image_map": image_map,
        "img_cands": img_cands, "bboxes": bboxes, "paths": paths,
        "geom": torch.from_numpy(np.concatenate(geom_parts, axis=0)),
        "cand_cat": torch.tensor(cat_parts, dtype=torch.long), "global_cat": np.array(cat_parts),
        "global_of_ann": global_of_ann, "expressions": expressions, "text_map": text_map,
        "n_cands": g,
    }


def group_by_image(split):
    groups = defaultdict(list)
    for e, p in enumerate(split["img_pos"].tolist()):
        groups[p].append(e)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(KEYS))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--imgs-per-step", type=int, default=12)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--crop", type=int, default=160)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    device = base.DEVICE
    if device.type != "cuda" and not args.allow_cpu:
        print("No GPU found. Fine-tuning needs a GPU (use Runtime > Change runtime type > T4 GPU).")
        return
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    S = args.crop

    name = KEYS[args.model]
    vision, text, tag, logged = ens.MODELS[name]
    base.VISION_MODEL_NAME = vision
    base.USE_CATEGORY = True
    print("=" * 72)
    print(f"FINE-TUNING THE BACKBONE: {name}" + ("   [QUICK SMOKE TEST]" if args.quick else ""))
    print("=" * 72)

    data = prepare(args.quick)
    rows, img_cands = data["rows"], data["img_cands"]
    cmax = max(len(c) for c in img_cands)

    # ---- dev slice of the TRAINING images (same rule as the earlier runs) ----
    train_images = sorted({r["image_id"] for r in rows["train"]})
    random.Random(SEED).shuffle(train_images)
    dev_images = set(train_images[:max(1, int(len(train_images) * DEV_FRACTION))])
    dev_rows = [r for r in rows["train"] if r["image_id"] in dev_images]
    train_rows = [r for r in rows["train"] if r["image_id"] not in dev_images]
    mk = lambda rs: base.make_split(rs, data["image_map"], data["text_map"], data["global_of_ann"], img_cands)
    splits = {"train": mk(train_rows), "dev": mk(dev_rows),
              "val": mk(rows["val"]), "testA": mk(rows["testA"]), "testB": mk(rows["testB"])}
    groups = {k: group_by_image(v) for k, v in splits.items()}
    print("Expressions: " + " | ".join(f"{k}={len(v['rows']):,}" for k, v in splits.items()))

    # ---- crop cache (only the images this run needs) ----
    needed = sorted({p for k in groups for p in groups[k]})
    jobs = [(p, data["paths"][p], data["bboxes"][p], int(img_cands[p][0])) for p in needed]
    cache_root = Path(os.environ.get("EIVG_FT_CACHE", "/content/ft_cache" if Path("/content").is_dir()
                                     else str(base.DATASET_DIR / "ft_cache")))
    crops_path, ctx_path = build_crop_cache(cache_root, S, jobs, data["n_cands"],
                                            len(data["used_ids"]), "quick" if args.quick else "full")
    crops_mm = np.load(crops_path, mmap_mode="r")
    ctx_mm = np.load(ctx_path, mmap_mode="r")

    # ---- text side (frozen and cached, or the BiGRU) ----
    if text == "bigru":
        counts = Counter()
        for rec in data["records"]:
            if str(rec.get("split", "")) == "train":
                counts.update(ens.tokenize(str(rec.get("expression", ""))))
        vocab = {"<pad>": 0, "<unk>": 1}
        for word, c in counts.items():
            if c >= 2:
                vocab[word] = len(vocab)
        txt = ens.bigru_text_features(data["expressions"], vocab)
    else:
        base.TEXT_MODEL_NAME = text
        txt = base.cache_text_features(data["expressions"])
    text_feats, text_masks = txt["feats"], txt["masks"]

    # ---- models: pretrained backbone + the head you already trained ----
    backbone = timm.create_model(vision, pretrained=True, num_classes=0).to(device)
    cfg = getattr(backbone, "pretrained_cfg", None) or {}
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406)), device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225)), device=device).view(1, 3, 1, 1)
    backbone.eval()
    with torch.no_grad():
        D = backbone(torch.zeros(1, 3, S, S, device=device)).shape[1]
    if text == "bigru":
        head = ens.GRUSelector(D, len(vocab))
    else:
        head = base.CandidateSelector(D, text_feats.shape[2])
    ckpt_path = base.DATASET_DIR / f"CandidateSelection_best_{tag}.pth"
    head.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"])
    head.to(device)
    n_bb = sum(p.numel() for p in backbone.parameters())
    n_head = sum(p.numel() for p in head.parameters())
    print(f"Backbone parameters (now trainable): {n_bb:,} | head parameters: {n_head:,}")

    def set_mode(train):
        head.train(train)
        backbone.train(train)
        if train:                        # keep BatchNorm statistics frozen (small batches)
            for m in backbone.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()

    # ---- batch assembly (CPU) and forward (GPU) ----
    def cpu_batch(split, by_img, P):
        exprs = [e for p in P for e in by_img[p]]
        local = {p: j for j, p in enumerate(P)}
        img_pos = split["img_pos"]
        crops, counts = [], []
        geom = torch.zeros((len(P), cmax_b(P), base.GEOM_DIM))
        cat = torch.zeros((len(P), cmax_b(P)), dtype=torch.long)
        valid = torch.zeros((len(P), cmax_b(P)), dtype=torch.bool)
        for j, p in enumerate(P):
            cids = img_cands[p]
            n, start = len(cids), int(cids[0])
            crops.append(crops_mm[start:start + n])
            counts.append(n)
            geom[j, :n] = data["geom"][cids]
            cat[j, :n] = data["cand_cat"][cids]
            valid[j, :n] = True
        idx = torch.tensor(exprs, dtype=torch.long)
        return {
            "crops": torch.from_numpy(np.concatenate(crops, axis=0)),
            "ctx": torch.from_numpy(np.stack([ctx_mm[p] for p in P])),
            "counts": counts, "geom": geom, "cat": cat, "valid": valid,
            "e_local": torch.tensor([local[int(img_pos[e])] for e in exprs], dtype=torch.long),
            "target": split["target_pos"][idx], "txt": split["txt_idx"][idx], "exprs": exprs,
        }

    def cmax_b(P):
        return max(len(img_cands[p]) for p in P)

    def to_float(x, train):
        x = x.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        if train:                        # mild brightness/contrast jitter (no flips: left/right matter)
            alpha = 1.0 + (torch.rand(x.shape[0], 1, 1, 1, device=device) - 0.5) * 0.3
            beta = (torch.rand(x.shape[0], 1, 1, 1, device=device) - 0.5) * 0.1
            x = (x * alpha + beta).clamp_(0.0, 1.0)
        return (x - mean) / std

    def forward(b, train):
        crops, ctx = to_float(b["crops"], train), to_float(b["ctx"], train)
        feats = backbone(torch.cat([crops, ctx], dim=0))
        M = crops.shape[0]
        cmax_here = b["geom"].shape[1]
        parts = torch.split(feats[:M], b["counts"])
        cand = torch.stack([F.pad(p, (0, 0, 0, cmax_here - p.shape[0])) for p in parts])
        e = b["e_local"].to(device)
        txt_idx = b["txt"]
        return head(cand[e], feats[M:][e], b["geom"].to(device)[e], b["cat"].to(device)[e],
                    b["valid"].to(device)[e], text_feats[txt_idx].float().to(device),
                    text_masks[txt_idx].to(device))

    @torch.no_grad()
    def evaluate(name_, chunk=24):
        set_mode(False)
        split, by_img = splits[name_], groups[name_]
        probs = np.zeros((len(split["rows"]), cmax), dtype=np.float32)
        positions = sorted(by_img)
        for i in range(0, len(positions), chunk):
            b = cpu_batch(split, by_img, positions[i:i + chunk])
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = forward(b, False)
            p = torch.softmax(logits.float(), dim=1).cpu().numpy()
            probs[b["exprs"], :p.shape[1]] = p
        return probs, ens.metrics_from_probs(probs, split, img_cands, data["global_cat"])

    # ---- step 0: must reproduce the frozen result (sanity check) ----
    _, m0 = evaluate("dev")
    print(f"Step 0 (pretrained backbone + your trained head): dev accuracy = {m0['acc']:.2f}%  "
          "(should be close to your frozen-run dev accuracy)")

    # ---- training ----
    opt = torch.optim.AdamW([
        {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": args.backbone_lr},
        {"params": [p for p in head.parameters() if p.requires_grad], "lr": args.head_lr}],
        weight_decay=1e-2)
    train_pos = sorted(groups["train"])
    K = args.imgs_per_step
    steps_per_epoch = math.ceil(len(train_pos) / K)
    epochs = 1 if args.quick else args.epochs
    total_steps = epochs * steps_per_epoch
    warmup = max(1, min(200, total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              0.02 + 0.98 * 0.5 * (1 + math.cos(
                                                  math.pi * (s - warmup) / max(1, total_steps - warmup))))
    try:
        scaler = torch.amp.GradScaler("cuda")
    except Exception:
        scaler = torch.cuda.amp.GradScaler()
    out_dir = base.DATASET_DIR
    best_dev, best_epoch, best_state, stale, history = m0["acc"], 0, None, 0, []
    best_state = {"backbone": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
                  "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
    pool, start = ThreadPoolExecutor(1), time.time()

    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(train_pos)).tolist()
        batches = [[train_pos[j] for j in order[i:i + K]] for i in range(0, len(order), K)]
        fut = pool.submit(cpu_batch, splits["train"], groups["train"], batches[0])
        running, n_steps = 0.0, 0
        for bi in range(len(batches)):
            b = fut.result()
            if bi + 1 < len(batches):
                fut = pool.submit(cpu_batch, splits["train"], groups["train"], batches[bi + 1])
            set_mode(True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = forward(b, True)
            loss = F.cross_entropy(logits.float(), b["target"].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {bi}; stop and report this.")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += float(loss.detach())
            n_steps += 1
            if (bi + 1) % 200 == 0:
                done = (epoch - 1) * steps_per_epoch + bi + 1
                eta = (time.time() - start) / done * (total_steps - done) / 60
                print(f"  epoch {epoch} step {bi + 1}/{steps_per_epoch} | loss {running / n_steps:.4f} | "
                      f"about {eta:.0f} min left overall", flush=True)
        _, md = evaluate("dev")
        history.append({"epoch": epoch, "train_loss": round(running / max(1, n_steps), 5), "dev acc (%)": round(md["acc"], 2)})
        print(f"Epoch {epoch:02d}/{epochs} | loss={running / max(1, n_steps):.4f} | dev accuracy={md['acc']:.2f}% "
              f"| {(time.time() - start) / 60:.1f} min", flush=True)
        if md["acc"] > best_dev:
            best_dev, best_epoch, stale = md["acc"], epoch, 0
            best_state = {"backbone": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
                          "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
            if not args.quick:
                torch.save({"state": best_state, "epoch": epoch, "dev_acc": best_dev},
                           out_dir / f"FT_best_{args.model}.pth")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"No dev improvement for {args.patience} epochs; stopping early.")
                break

    # ---- final evaluation (val / testA / testB) with the best epoch ----
    backbone.load_state_dict(best_state["backbone"])
    head.load_state_dict(best_state["head"])
    results, all_probs = {}, {}
    for s in ("val", "testA", "testB"):
        all_probs[s], results[s] = evaluate(s)
    pooled = 100.0 * (results["testA"]["correct"] + results["testB"]["correct"]) / (
        results["testA"]["n"] + results["testB"]["n"])
    row = {"Model": name + " (fine-tuned)", "Best epoch": best_epoch,
           "val acc (%)": round(results["val"]["acc"], 2), "testA acc (%)": round(results["testA"]["acc"], 2),
           "testB acc (%)": round(results["testB"]["acc"], 2), "test A+B pooled (%)": round(pooled, 2),
           "val macro P (%)": round(results["val"]["macro_p"], 2), "val macro R (%)": round(results["val"]["macro_r"], 2),
           "val macro F1 (%)": round(results["val"]["macro_f1"], 2), "Training time (min)": round((time.time() - start) / 60, 1),
           "Quick test": args.quick}
    tail = "_quick" if args.quick else ""
    pd.DataFrame([row]).to_csv(out_dir / f"FT_results_{args.model}{tail}.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / f"FT_history_{args.model}{tail}.csv", index=False)
    if not args.quick:
        np.savez_compressed(out_dir / f"FT_probs_{args.model}.npz",
                            **{s: all_probs[s].astype(np.float16) for s in all_probs})

    print("\n" + "=" * 72)
    print("FINAL RESULTS (fine-tuned) vs your frozen run")
    print("=" * 72)
    print(f"{'':28s}{'val':>8s}{'testA':>8s}{'testB':>8s}")
    print(f"{'frozen (training log)':28s}{logged[0]:8.2f}{logged[1]:8.2f}{logged[2]:8.2f}")
    print(f"{'fine-tuned backbone':28s}{row['val acc (%)']:8.2f}{row['testA acc (%)']:8.2f}{row['testB acc (%)']:8.2f}")
    print(f"test A+B pooled: {pooled:.2f} | val macro P/R/F1: {row['val macro P (%)']}/{row['val macro R (%)']}/{row['val macro F1 (%)']}")
    print("Micro precision/recall/F1 equal accuracy (one prediction per expression).")
    if args.quick:
        print("QUICK TEST: tiny subset and 1 epoch. These numbers are NOT for the paper.")


if __name__ == "__main__":
    main()
