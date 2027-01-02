"""
Shorter, stronger training recipe for the candidate-selection models (no YOLO needed)
-------------------------------------------------------------------------------------
Same protocol as the other RefCOCO_*.py scripts: ground-truth COCO boxes are the
candidates, the same splits, the same dev slice of training images picks the epoch, and
val/testA/testB are only evaluated once at the end. The text encoder is the BiGRU.

What is different from the 30-epoch recipe (each part can be switched off):
  * --epochs 10    the logs in Dataset/*history*.csv show dev accuracy flat after epoch
                   4-8 while the training loss keeps falling, which is overfitting
  * flip           half of the training samples are mirrored: box positions are mirrored
                   and "left"/"right" are swapped in the sentence (--no-flip)
  * smooth         label smoothing over the valid candidates of the image (--smooth 0)
  * ema            evaluates a running average of the weights (--no-ema)
  * relation       attention between candidates also sees their relative position, size
                   and whether they share a category (--no-relation)

--vision picks the image network. Its features are cached once, as in the base script:
  none            no image at all: sentence + box geometry + category. Runs on a CPU and
                  needs no image or feature download. Useful as a fusion partner and to
                  show how much of RefCOCO is solved without looking at pixels.
  resnet18 | efficientnet_b0 | mobilenetv4    use the caches from download_oversized.py
  mobileclip2_s0  MobileCLIP2-S0, an image network trained on image-text pairs for phones
                  (needs the images once, to build its cache)
  yolo26n         for a like-for-like comparison with the paper's model

Run from the repository root:
    python scripts/run_refcoco.py RefCOCO_Improved.py --vision none
    python scripts/run_refcoco.py RefCOCO_Improved.py --vision resnet18
    python scripts/run_refcoco.py RefCOCO_Improved.py --vision mobileclip2_s0
    python scripts/run_refcoco.py RefCOCO_Improved.py --baseline --vision none   # old recipe

Writes Improved_{results,history}_<tag>.csv, Improved_probs_<tag>.npz and
Improved_best_<tag>.pth to the Dataset folder. RefCOCO_Fusion.py combines the .npz files.
"""

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT as base  # noqa: E402

VISION = {  # name -> (timm model, crop size)
    "none": (None, 0),
    "resnet18": ("resnet18", 160),
    "efficientnet_b0": ("efficientnet_b0", 160),
    "mobilenetv4": ("mobilenetv4_conv_small.e2400_r224_in1k", 160),
    "mobileclip2_s0": ("fastvit_mci0.apple_mclip2_dfndr2b", 256),
    "yolo26n": ("yolo26n", 160),
}
EVAL_SPLITS = ("val", "testA", "testB")
MAX_CANDS = 75          # column count of the FT_probs_*.npz files, so they can be averaged
SEED = base.SEED
DEVICE = base.DEVICE
SWAP = {"left": "right", "right": "left"}


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def mirror_word(word):
    """left -> right, leftmost -> rightmost, lefthand -> righthand, and the reverse."""
    for side, other in SWAP.items():
        if word.startswith(side):
            return other + word[len(side):]
    return word


# ------------------------------------------------------------------ data
def load_tables(quick):
    with base.DATA_JSON.open("r", encoding="utf-8") as f:
        records = json.load(f)
    with base.find_instances_json().open("r", encoding="utf-8") as f:
        inst = json.load(f)
    meta = {im["id"]: (im["file_name"], im["width"], im["height"]) for im in inst["images"]}
    anns_by_img = defaultdict(list)
    for a in inst["annotations"]:
        anns_by_img[a["image_id"]].append({"id": a["id"], "bbox": a["bbox"], "category_id": a["category_id"]})
    index = {fn.lower(): base.IMAGE_SEARCH_ROOT / fn for fn, _, _ in meta.values()}
    rows = base.build_rows(records, anns_by_img, index)
    if quick:                                   # same subset as the other --quick runs
        rows["train"] = rows["train"][:3000]
        for s in EVAL_SPLITS:
            rows[s] = rows[s][:500]

    image_ids = sorted({r["image_id"] for s in base.SPLITS for r in rows[s]})
    boxes, geom, geom_flip, cats, first, paths, bboxes = [], [], [], [], [], [], []
    position, n = {}, 0
    for i in image_ids:
        fname, W, H = meta[i]
        anns = sorted(anns_by_img[i], key=lambda a: a["id"])
        mirrored = [{**a, "bbox": [W - a["bbox"][0] - a["bbox"][2], *a["bbox"][1:]]} for a in anns]
        geom.append(base.candidate_geometry(anns, W, H))
        geom_flip.append(base.candidate_geometry(mirrored, W, H))
        cats.extend(a["category_id"] for a in anns)
        bboxes.append([a["bbox"] for a in anns])
        paths.append(index[fname.lower()])
        position.update({a["id"]: k for k, a in enumerate(anns)})
        first.append(n)
        n += len(anns)
    counts = Counter(w for r in records if r.get("split") == "train" for w in tokenize(str(r["expression"])))
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, c in counts.items():
        if c >= 2:
            vocab[w] = len(vocab)
    return {"rows": rows, "image_ids": image_ids, "paths": paths, "bboxes": bboxes,
            "geom": torch.from_numpy(np.concatenate(geom)), "geom_flip": torch.from_numpy(np.concatenate(geom_flip)),
            "cat": torch.tensor(cats), "first": torch.tensor(first), "count": torch.tensor([len(b) for b in bboxes]),
            "position": position, "vocab": vocab}


def encode(rows, t):
    L = base.MAX_TEXT_LENGTH
    img = {i: k for k, i in enumerate(t["image_ids"])}
    ids, flip_ids = torch.zeros((len(rows), L), dtype=torch.long), torch.zeros((len(rows), L), dtype=torch.long)
    length = torch.zeros(len(rows), dtype=torch.long)
    for k, r in enumerate(rows):
        words = tokenize(r["expression"])[:L] or ["<unk>"]
        ids[k, :len(words)] = torch.tensor([t["vocab"].get(w, 1) for w in words])
        flip_ids[k, :len(words)] = torch.tensor([t["vocab"].get(mirror_word(w), 1) for w in words])
        length[k] = len(words)
    return {"rows": rows, "ids": ids, "flip_ids": flip_ids, "length": length,
            "img": torch.tensor([img[r["image_id"]] for r in rows]),
            "target": torch.tensor([t["position"][r["ann_id"]] for r in rows])}


def make_batch(split, idx, t, vis, flip):
    img = split["img"][idx]
    count = t["count"][img]
    slot = torch.arange(int(count.max()))
    valid = slot < count[:, None]
    cand = (t["first"][img][:, None] + slot) * valid
    f = flip[:, None, None]
    L = int(split["length"][idx].max())
    batch = {"geom": torch.where(f, t["geom_flip"][cand], t["geom"][cand]), "cat": t["cat"][cand],
             "ids": torch.where(flip[:, None], split["flip_ids"][idx], split["ids"][idx])[:, :L],
             "length": split["length"][idx], "valid": valid, "target": split["target"][idx]}
    if vis is not None:       # pooled features barely change under mirroring, so they are reused
        batch["crop"], batch["ctx"] = vis["crop"][cand].float(), vis["ctx"][img].float()
    return {k: v if k == "length" else v.to(DEVICE) for k, v in batch.items()}


# ----------------------------------------------------------------- model
class RelationLayer(nn.Module):
    """Pre-norm transformer layer whose attention gets a bias from candidate-pair geometry."""

    def __init__(self, dim, heads=8, drop=0.1):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.att = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Dropout(drop), nn.Linear(512, dim))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        y = self.n1(x)
        x = x + self.drop(self.att(y, y, y, attn_mask=mask, need_weights=False)[0])
        return x + self.drop(self.ff(self.n2(x)))


class Selector(nn.Module):
    """The base CandidateSelector + BiGRU, with optional image input and optional relation bias."""

    def __init__(self, vocab_size, vis_dim=None, relation=True, hidden=256, n_categories=92):
        super().__init__()
        self.relation = relation
        if vis_dim:
            self.crop_proj = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, hidden))
            self.ctx_proj = nn.Sequential(nn.LayerNorm(vis_dim), nn.Linear(vis_dim, hidden))
        self.geom = nn.Sequential(nn.Linear(base.GEOM_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.cat_emb = nn.Embedding(n_categories, hidden)
        self.cand_norm = nn.LayerNorm(hidden)
        self.emb = nn.Embedding(vocab_size, 300, padding_idx=0)
        self.emb_drop, self.drop = nn.Dropout(0.2), nn.Dropout(0.1)
        self.gru = nn.GRU(300, 256, batch_first=True, bidirectional=True)
        self.text_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, hidden), nn.LayerNorm(hidden))
        self.cross = nn.MultiheadAttention(hidden, 8, dropout=0.1, batch_first=True)
        self.cross_norm = nn.LayerNorm(hidden)
        self.layers = nn.ModuleList(RelationLayer(hidden) for _ in range(2))
        if relation:
            self.pair = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 8))
        self.scorer = nn.Sequential(nn.Linear(hidden * 3, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def pair_bias(self, geom, cat):
        cx, cy, w, h = geom[..., 7], geom[..., 8], geom[..., 4].clamp(min=1e-3), geom[..., 5].clamp(min=1e-3)
        diff = lambda v: v[:, :, None] - v[:, None, :]
        same = (cat[:, :, None] == cat[:, None, :]).float()
        gap = (diff(cx) ** 2 + diff(cy) ** 2).sqrt()
        return self.pair(torch.stack((diff(cx), diff(cy), diff(w.log()), diff(h.log()), gap, same), -1))

    def forward(self, b):
        x = self.geom(b["geom"]) + self.cat_emb(b["cat"])
        if "crop" in b:
            x = x + self.crop_proj(b["crop"]) + self.ctx_proj(b["ctx"]).unsqueeze(1)
        x = self.drop(self.cand_norm(x))
        packed = pack_padded_sequence(self.emb_drop(self.emb(b["ids"])), b["length"].cpu(),
                                      batch_first=True, enforce_sorted=False)
        words, _ = pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=b["ids"].shape[1])
        words = self.text_proj(words)
        pad = b["ids"] == 0
        x = self.cross_norm(x + self.cross(x, words, words, key_padding_mask=pad, need_weights=False)[0])
        B, N, _ = x.shape
        mask = torch.zeros((B, 8, N, N), device=x.device)
        if self.relation:
            mask = mask + self.pair_bias(b["geom"], b["cat"]).permute(0, 3, 1, 2)
        mask = mask.masked_fill(~b["valid"][:, None, None, :], -1e4).reshape(B * 8, N, N)
        for layer in self.layers:
            x = layer(x, mask)
        keep = (~pad).unsqueeze(-1).to(words.dtype)
        sent = ((words * keep).sum(1) / keep.sum(1)).unsqueeze(1).expand_as(x)
        return self.scorer(torch.cat((x, sent, x * sent), -1)).squeeze(-1).masked_fill(~b["valid"], -1e4)


def selection_loss(logits, target, valid, smooth):
    logp = F.log_softmax(logits, -1)
    nll = -logp.gather(1, target[:, None]).squeeze(1)
    if not smooth:
        return nll.mean()
    uniform = -(logp * valid).sum(1) / valid.sum(1)
    return ((1 - smooth) * nll + smooth * uniform).mean()


# ------------------------------------------------------------ train / eval
def eval_batches(split, t, size=256):
    """Group images with a similar number of candidates, which avoids padding."""
    return torch.argsort(t["count"][split["img"]], stable=True).split(size)


@torch.no_grad()
def probabilities(model, split, t, vis):
    model.eval()
    out = np.zeros((len(split["rows"]), MAX_CANDS), dtype=np.float32)
    for idx in eval_batches(split, t):
        p = model(make_batch(split, idx, t, vis, torch.zeros(len(idx), dtype=torch.bool))).float().softmax(-1)
        out[idx.numpy(), :p.shape[1]] = p.cpu().numpy()
    return out


def metrics(P, split, t):
    pred = P.argmax(1)
    target = split["target"].numpy()
    first, cat = t["first"][split["img"]].numpy(), t["cat"].numpy()
    ok = pred == target
    mp, mr, mf = base.macro_prf(cat[first + target], cat[first + pred], ok)
    return {"Samples": len(ok), "Accuracy (%)": round(100 * float(ok.mean()), 2), "Macro precision (%)": round(mp, 2),
            "Macro recall (%)": round(mr, 2), "Macro F1 (%)": round(mf, 2)}


def train_batches(split, t, size):
    """Shuffle, then sort by candidate count inside large chunks: random batches, little padding."""
    order = torch.randperm(len(split["rows"]))
    batches = []
    for chunk in order.split(size * 50):
        batches += list(chunk[torch.argsort(t["count"][split["img"][chunk]])].split(size))
    random.shuffle(batches)
    return batches


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vision", default="none", choices=list(VISION))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=SEED)
    for name in ("flip", "ema", "relation"):
        ap.add_argument(f"--no-{name}", action="store_true")
    ap.add_argument("--baseline", action="store_true", help="the original recipe: 30 epochs, patience 8, no additions")
    ap.add_argument("--tag", default="")
    ap.add_argument("--quick", action="store_true", help="small subset; results are not for the paper")
    a = ap.parse_args()
    if a.baseline:
        a.epochs, a.patience, a.batch, a.lr, a.smooth = 30, 8, 64, 3e-4, 0.0
        a.no_flip = a.no_ema = a.no_relation = True
    tag = a.tag or f"{a.vision}__BiGRU__{'baseline' if a.baseline else 'improved'}__s{a.seed}"
    tag += "_quick" if a.quick else ""
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    print(f"RUN {tag} | device {DEVICE} | {vars(a)}", flush=True)

    t = load_tables(a.quick)
    images = sorted({r["image_id"] for r in t["rows"]["train"]})
    random.Random(SEED).shuffle(images)           # always the same dev images, whatever --seed is
    dev_images = set(images[:max(1, int(len(images) * base.DEV_FRACTION))])
    rows = {"train": [r for r in t["rows"]["train"] if r["image_id"] not in dev_images],
            "dev": [r for r in t["rows"]["train"] if r["image_id"] in dev_images],
            **{s: t["rows"][s] for s in EVAL_SPLITS}}
    split = {s: encode(r, t) for s, r in rows.items()}
    print("expressions:", {s: len(r) for s, r in rows.items()}, flush=True)

    vis, vis_params = None, 0
    name, crop = VISION[a.vision]
    if name:
        base.VISION_MODEL_NAME, base.CROP_SIZE = name, crop
        base.CACHE_SUFFIX = "_quick" if a.quick else ""
        if name == "yolo26n":
            import RefCOCO_Run_YOLO26n as yolo
            base.timm.create_model = yolo._create_model
        cache = base.CACHE_DIR / f"cand_feats_bf16_{base._tag(name)}_{crop}{base.CACHE_SUFFIX}.pt"
        if not cache.is_file() and not t["paths"][0].is_file():
            sys.exit(f"{cache.name} is missing and the COCO images were not found. Get the cache with "
                     "scripts/download_oversized.py, or the images with scripts/download_images.py.")
        vis = base.cache_visual_features(t["image_ids"], t["paths"], t["bboxes"])
        vis_params = int(vis["visual_params"])
        for k in ("crop", "ctx"):
            vis[k] = vis[k].nan_to_num(nan=0.0, posinf=1e4, neginf=-1e4)

    model = Selector(len(t["vocab"]), vis["crop"].shape[1] if vis else None, not a.no_relation).to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters {trainable:,} | with frozen image network {trainable + vis_params:,}", flush=True)
    averaged = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=base.WEIGHT_DECAY)
    steps = a.epochs * math.ceil(len(rows["train"]) / a.batch)
    warm = max(1, min(300, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.02 + 0.49 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    best, best_epoch, best_state, history, step, start = -1.0, 0, None, [], 0, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        batches = train_batches(split["train"], t, a.batch)
        for idx in batches:
            flip = torch.zeros(len(idx), dtype=torch.bool) if a.no_flip else torch.rand(len(idx)) < 0.5
            b = make_batch(split["train"], idx, t, vis, flip)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                logits = model(b)
            loss = selection_loss(logits.float(), b["target"], b["valid"], a.smooth)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if not a.no_ema:
                decay = min(0.999, (1 + step) / (10 + step))
                with torch.no_grad():
                    for avg, p in zip(averaged.parameters(), model.parameters()):
                        avg.lerp_(p, 1 - decay)
            total += float(loss.detach())
        candidate = model if a.no_ema else averaged
        dev = metrics(probabilities(candidate, split["dev"], t, vis), split["dev"], t)["Accuracy (%)"]
        minutes = (time.time() - start) / 60
        history.append({"epoch": epoch, "train_loss": round(total / len(batches), 5), "dev accuracy (%)": dev,
                        "minutes": round(minutes, 2)})
        print(f"epoch {epoch:02d}/{a.epochs} | loss {total / len(batches):.4f} | dev {dev:.2f}% | {minutes:.1f} min", flush=True)
        if dev > best:
            best, best_epoch = dev, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()}
        elif epoch - best_epoch >= a.patience:
            print(f"no dev improvement for {a.patience} epochs; stopping")
            break

    model.load_state_dict(best_state)
    probs = {s: probabilities(model, split[s], t, vis) for s in EVAL_SPLITS}
    table = pd.DataFrame([{"Split": s, **metrics(probs[s], split[s], t), "Best epoch": best_epoch,
                           "Epochs run": len(history), "Dev accuracy (%)": best, "Trainable parameters": trainable,
                           "Total parameters": trainable + vis_params,
                           "Training time (min)": round((time.time() - start) / 60, 2)} for s in EVAL_SPLITS])
    out = base.DATASET_DIR
    table.to_csv(out / f"Improved_results_{tag}.csv", index=False)
    pd.DataFrame(history).to_csv(out / f"Improved_history_{tag}.csv", index=False)
    np.savez_compressed(out / f"Improved_probs_{tag}.npz", **{s: p.astype(np.float16) for s, p in probs.items()})
    torch.save({"model_state_dict": best_state, "epoch": best_epoch, "dev_accuracy": best, "args": vars(a),
                "vocab": t["vocab"]}, out / f"Improved_best_{tag}.pth")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
