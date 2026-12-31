"""
Ensemble of the trained candidate-selection models (no new training)
--------------------------------------------------------------------
Loads the best checkpoints your runs saved in the Dataset folder
(CandidateSelection_best_*.pth), computes each model's probability for every
candidate object, AVERAGES the probabilities, and picks the highest-scoring candidate.

  * 'Top-3 ensemble' : ResNet-18+BiGRU, EfficientNet-B0+DistilBERT, MobileNetV4+BiGRU
  * 'All-4 ensemble' : the three above + MobileNetV4+MobileBERT

First it re-computes each SINGLE model and compares it with the accuracy printed during
training. If they differ by more than ~0.15 points, something is wrong; do not use the
ensemble numbers until that is resolved.

Honest use of the results:
  * An ensemble runs several models per query, so it is NOT the efficient model. Report
    it as an accuracy-oriented reference.
  * Choose which ensemble to report using the VALIDATION column, then quote testA/testB
    for that choice. Do not pick whichever looks best on the test sets.

COCO images are NOT required (features are cached on Drive; image sizes come from
instances.json). Needs the cached features and checkpoints from your full runs.

Colab:
    !pip -q install timm transformers
    %env EIVG_DATASET_DIR=/content/drive/MyDrive/Efficient_InstanceVG/Dataset
    %cd /content/drive/MyDrive/Efficient_InstanceVG/Scripts
    !python RefCOCO_Ensemble.py
Keep RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT.py in the same folder.
"""

import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT as base

# key: (vision backbone, text encoder, checkpoint tag, accuracies printed by the training run)
MODELS = {
    "ResNet-18 + BiGRU": ("resnet18", "bigru", "resnet18__BiGRU__cat1", (79.78, 78.89, 81.96)),
    "EfficientNet-B0 + DistilBERT": ("efficientnet_b0", "distilbert-base-uncased",
                                     "efficientnet__uncased__cat1", (79.16, 78.06, 80.73)),
    "MobileNetV4 + BiGRU": ("mobilenetv4_conv_small.e2400_r224_in1k", "bigru",
                            "mobilenetv4__BiGRU__cat1", (78.33, 78.03, 79.37)),
    "MobileNetV4 + MobileBERT": ("mobilenetv4_conv_small.e2400_r224_in1k", "google/mobilebert-uncased",
                                 "mobilenetv4__uncased__cat1", (77.80, 77.57, 78.25)),
}
ENSEMBLES = {
    "Top-3 ensemble": ["ResNet-18 + BiGRU", "EfficientNet-B0 + DistilBERT", "MobileNetV4 + BiGRU"],
    "All-4 ensemble": list(MODELS),
}
SPLITS_EVAL = ("val", "testA", "testB")
DEVICE = base.DEVICE


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


class GRUSelector(base.CandidateSelector):
    """Same architecture as the ResNet-18/MobileNetV4 + BiGRU runs."""

    def __init__(self, vis_dim, vocab_size):
        super().__init__(vis_dim, 512)
        self.emb = nn.Embedding(vocab_size, 300, padding_idx=0)
        self.emb_drop = nn.Dropout(0.2)
        self.gru = nn.GRU(300, 256, batch_first=True, bidirectional=True)

    def forward(self, crop, ctx, geom, cat, valid, text, text_mask):
        ids = text.squeeze(-1).long()
        lengths = text_mask.sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(self.emb_drop(self.emb(ids)), lengths,
                                      batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))
        return super().forward(crop, ctx, geom, cat, valid, out, text_mask)


def bigru_text_features(expressions, vocab):
    L = base.MAX_TEXT_LENGTH
    ids = torch.zeros((len(expressions), L, 1), dtype=torch.int32)
    masks = torch.zeros((len(expressions), L), dtype=torch.bool)
    for i, expr in enumerate(expressions):
        toks = [vocab.get(w, 1) for w in tokenize(expr)][:L] or [1]
        ids[i, :len(toks), 0] = torch.tensor(toks, dtype=torch.int32)
        masks[i, :len(toks)] = True
    return {"keys": expressions, "feats": ids, "masks": masks, "text_params": 0}


@torch.no_grad()
def model_probs(model, split, d, cmax, batch=128):
    """Softmax probability of every candidate, padded to cmax columns."""
    model.eval()
    n = len(split["rows"])
    out = np.zeros((n, cmax), dtype=np.float32)
    for begin in range(0, n, batch):
        idx = torch.arange(begin, min(begin + batch, n))
        *inputs, _ = base.make_batch(split, idx, d)
        p = torch.softmax(model(*inputs).float(), dim=1).cpu().numpy()
        out[begin:begin + len(idx), :p.shape[1]] = p
    return out


def metrics_from_probs(P, split, img_cands, global_cat):
    pred_pos = P.argmax(axis=1)
    correct = pred_pos == split["target_pos"].numpy()
    target_cat = np.array([r["category_id"] for r in split["rows"]])
    pred_global = np.array([int(img_cands[int(p)][int(q)]) for p, q in zip(split["img_pos"], pred_pos)])
    mp, mr, mf = base.macro_prf(target_cat, global_cat[pred_global], correct)
    return {"acc": 100.0 * float(correct.mean()), "n": int(len(correct)),
            "macro_p": mp, "macro_r": mr, "macro_f1": mf, "correct": int(correct.sum())}


def main():
    print("=" * 72)
    print("ENSEMBLE OF TRAINED CANDIDATE-SELECTION MODELS")
    print("=" * 72)
    print("Device:", DEVICE, "| dataset dir:", base.DATASET_DIR)

    with base.DATA_JSON.open("r", encoding="utf-8") as f:
        records = json.load(f)
    with base.find_instances_json().open("r", encoding="utf-8") as f:
        inst = json.load(f)
    image_meta = {im["id"]: (im["file_name"], im["width"], im["height"]) for im in inst["images"]}
    anns_by_img = defaultdict(list)
    for a in inst["annotations"]:
        anns_by_img[a["image_id"]].append({"id": a["id"], "bbox": a["bbox"], "category_id": a["category_id"]})
    del inst
    # existence is not needed because the features are cached; use instances.json metadata
    image_index = {fn.lower(): Path(fn) for fn, _, _ in image_meta.values()}

    rows = base.build_rows(records, anns_by_img, image_index)

    used_ids = sorted({r["image_id"] for s in base.SPLITS for r in rows[s]})
    image_map = {i: k for k, i in enumerate(used_ids)}
    img_cands, bboxes_per_image, geom_parts, cat_parts, global_of_ann, g = [], [], [], [], {}, 0
    for i in used_ids:
        anns = sorted(anns_by_img[i], key=lambda a: a["id"])
        _, W, H = image_meta[i]
        geom_parts.append(base.candidate_geometry(anns, W, H))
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
    cmax = max(len(c) for c in img_cands)
    print(f"Images: {len(used_ids):,} | candidates: {g:,} | max per image: {cmax}")

    expressions = sorted({r["expression"].lower() for s in base.SPLITS for r in rows[s]})
    text_map = {k: i for i, k in enumerate(expressions)}
    splits = {s: base.make_split(rows[s], image_map, text_map, global_of_ann, img_cands)
              for s in SPLITS_EVAL}

    # vocabulary for the BiGRU models: exactly as in the training runs (train words, count >= 2)
    counts = Counter()
    for rec in records:
        if str(rec.get("split", "")) == "train":
            counts.update(tokenize(str(rec.get("expression", ""))))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, c in counts.items():
        if c >= 2:
            vocab[word] = len(vocab)
    print(f"BiGRU vocabulary size: {len(vocab):,} (training runs printed 4,152)")

    dummy_paths = [Path("unused")] * len(used_ids)
    probs, results = {}, []
    for name, (vision, text, tag, logged) in MODELS.items():
        ckpt_path = base.DATASET_DIR / f"CandidateSelection_best_{tag}.pth"
        if not ckpt_path.is_file():
            print(f"\nMISSING checkpoint for {name}: {ckpt_path}\n  -> skipping this model")
            continue
        print(f"\n--- {name} ---", flush=True)
        base.VISION_MODEL_NAME = vision
        base.USE_CATEGORY = True
        vis = base.cache_visual_features(used_ids, dummy_paths, bboxes_per_image)
        if text == "bigru":
            txt = bigru_text_features(expressions, vocab)
            model = GRUSelector(vis["crop"].shape[1], len(vocab))
        else:
            base.TEXT_MODEL_NAME = text
            txt = base.cache_text_features(expressions)
            model = base.CandidateSelector(vis["crop"].shape[1], txt["feats"].shape[2])
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(DEVICE)
        d = base.Data(vis, txt, geom, cand_cat, img_cands)
        probs[name] = {s: model_probs(model, splits[s], d, cmax) for s in SPLITS_EVAL}
        accs = [metrics_from_probs(probs[name][s], splits[s], img_cands, global_cat)["acc"]
                for s in SPLITS_EVAL]
        flag = "OK" if all(abs(a - l) <= 0.15 for a, l in zip(accs, logged)) else "CHECK - differs from training log"
        print(f"  reproduced val/testA/testB = {[round(a, 2) for a in accs]} | training log = {list(logged)} | {flag}")
        del model, d, vis, txt

    def summarize(label, members):
        per = {}
        for s in SPLITS_EVAL:
            P = np.mean([probs[m][s] for m in members], axis=0)
            per[s] = metrics_from_probs(P, splits[s], img_cands, global_cat)
        pooled = 100.0 * (per["testA"]["correct"] + per["testB"]["correct"]) / (per["testA"]["n"] + per["testB"]["n"])
        return {"Model": label, "val acc (%)": round(per["val"]["acc"], 2),
                "testA acc (%)": round(per["testA"]["acc"], 2), "testB acc (%)": round(per["testB"]["acc"], 2),
                "test A+B pooled (%)": round(pooled, 2),
                "val macro P (%)": round(per["val"]["macro_p"], 2),
                "val macro R (%)": round(per["val"]["macro_r"], 2),
                "val macro F1 (%)": round(per["val"]["macro_f1"], 2), "Members": len(members)}

    table = [summarize(m, [m]) for m in probs]
    for label, members in ENSEMBLES.items():
        present = [m for m in members if m in probs]
        if len(present) == len(members):
            table.append(summarize(label, present))
        else:
            print(f"\nSkipping '{label}': missing models {sorted(set(members) - set(present))}")

    df = pd.DataFrame(table)
    out = base.DATASET_DIR / "Ensemble_results.csv"
    df.to_csv(out, index=False)
    print("\n" + "=" * 72)
    print("RESULTS (single models re-computed + ensembles)")
    print("=" * 72)
    print(df.drop(columns=["Members"]).to_string(index=False))
    print(f"\nSaved: {out}")
    print("Micro precision/recall/F1 equal accuracy (one prediction per expression).")
    print("Ensembles run several models per query: report them as accuracy-oriented references.")
    print("Choose the ensemble by the VALIDATION column, then report its testA/testB numbers.")


if __name__ == "__main__":
    main()
