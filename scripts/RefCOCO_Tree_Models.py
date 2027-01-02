"""
XGBoost and random forest on the candidate-selection task
----------------------------------------------------------
Two ways to use tree models, with the same splits and candidates as the other scripts:

  train  Every candidate becomes one row: image features of the crop (PCA), box geometry,
         category and the words of the sentence. The trees learn "is this the target?".
         This is "YOLO + XGBoost" / "YOLO + random forest" when --vision yolo26n is used.
  stack  The trees combine the scores of the saved neural models (*.npz files). They are
         fitted on VAL, because the saved files hold no training-set scores. Report testA
         and testB only for this mode.

Settings are fixed or chosen by cross-validation on val. testA/testB are read once.

    pip install xgboost scikit-learn
    python scripts/run_refcoco.py RefCOCO_Tree_Models.py stack
    python scripts/run_refcoco.py RefCOCO_Tree_Models.py train --vision none
    python scripts/run_refcoco.py RefCOCO_Tree_Models.py train --vision yolo26n
"""

import argparse
import json
import os
import random
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import RefCOCO_Candidate_Selection_MobileNetV4_MobileBERT as base  # noqa: E402
import RefCOCO_Fusion as fusion  # noqa: E402
import RefCOCO_Improved as imp  # noqa: E402

WORDS = 200         # most frequent training words used as yes/no features
PCA_SIZE = 64


def expand(rows, t):
    """One line per (expression, candidate): expression number, candidate number, is-target."""
    place = {i: k for k, i in enumerate(t["image_ids"])}
    img = np.array([place[r["image_id"]] for r in rows])
    count, first = t["count"].numpy()[img], t["first"].numpy()[img]
    expr = np.repeat(np.arange(len(rows)), count)
    slot = np.arange(len(expr)) - np.repeat(np.cumsum(count) - count, count)
    target = np.array([t["position"][r["ann_id"]] for r in rows])
    return expr, first[expr] + slot, slot, slot == target[expr], img


def features(rows, t, words, names, crops):
    expr, cand, slot, is_target, _ = expand(rows, t)
    tokens = [imp.tokenize(r["expression"]) for r in rows]
    seen = np.zeros((len(rows), len(words)), dtype=np.float32)
    for k, toks in enumerate(tokens):
        for w in toks:
            if w in words:
                seen[k, words[w]] = 1
    cat = t["cat"].numpy()[cand]
    sentence = [" " + " ".join(x) + " " for x in tokens]
    named = np.array([any(f" {n} " in sentence[e] for n in names[c]) for e, c in zip(expr, cat)], dtype=np.float32)
    length = np.array([len(x) for x in tokens], dtype=np.float32)[expr]
    parts = [t["geom"].numpy()[cand], cat[:, None].astype(np.float32), named[:, None], length[:, None], seen[expr]]
    if crops is not None:
        parts.append(crops[cand])
    return np.concatenate(parts, 1).astype(np.float32), is_target, expr, slot


def stack_features(split, rows, t, logs):
    """Scores of every neural model for a candidate, and how they compare inside the image."""
    expr, cand, slot, is_target, img = expand(rows, t)
    parts = [t["geom"].numpy()[cand], t["cat"].numpy()[cand][:, None]]
    mean = np.mean([l[split] for l in logs], 0)
    for l in [*[l[split] for l in logs], mean]:
        value = l[expr, slot]
        rank = (l[expr] > value[:, None]).sum(1)
        parts += [value[:, None], (value - l.max(1)[expr])[:, None], rank[:, None]]
    return np.concatenate(parts, 1).astype(np.float32), is_target, expr, slot, np.array([r["image_id"] for r in rows])


def picks(score, expr, slot, n):
    table = np.full((n, imp.MAX_CANDS), -np.inf)
    table[expr, slot] = score
    return table.argmax(1)


def make(kind, seed=0):
    jobs = os.cpu_count()
    if kind == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.5,
                             min_child_weight=5, tree_method="hist", n_jobs=jobs, random_state=seed)
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(200, min_samples_leaf=5, max_features="sqrt", max_samples=0.5, n_jobs=jobs, random_state=seed)


def run_train(a, t):
    images = sorted({r["image_id"] for r in t["rows"]["train"]})
    random.Random(base.SEED).shuffle(images)                # the same held-out dev images as everywhere
    dev = set(images[:max(1, int(len(images) * base.DEV_FRACTION))])
    train = [r for r in t["rows"]["train"] if r["image_id"] not in dev]
    common = Counter(w for r in train for w in set(imp.tokenize(r["expression"]))).most_common(WORDS)
    words = {w: k for k, (w, _) in enumerate(common)}
    with base.find_instances_json().open(encoding="utf-8") as f:
        people = {"person": ["person", "man", "woman", "guy", "girl", "boy", "lady", "kid", "child", "player"]}
        names = {c["id"]: people.get(c["name"], c["name"].split() + [c["name"]]) for c in json.load(f)["categories"]}
    crops = None
    if a.vision != "none":
        from sklearn.decomposition import PCA
        name, size = imp.VISION[a.vision]
        file = base.CACHE_DIR / f"cand_feats_bf16_{base._tag(name)}_{size}{'_quick' if a.quick else ''}.pt"
        if not file.is_file():
            sys.exit(f"{file.name} is missing. Get it with scripts/download_oversized.py.")
        raw = imp.torch.load(file, map_location="cpu")
        if raw["keys"] != t["image_ids"]:
            sys.exit(f"{file.name} was made for other images.")
        raw = raw["crop"].float().nan_to_num().numpy()
        used = np.unique(expand(train, t)[1])
        crops = PCA(PCA_SIZE, random_state=0).fit(raw[used[:60000]]).transform(raw)
    X, y, _, _ = features(train, t, words, names, crops)
    print(f"{len(train):,} training expressions -> {len(X):,} rows x {X.shape[1]} features", flush=True)
    result = []
    for kind in a.models:
        start = time.time()
        model = make(kind).fit(X, y)
        row = {"Model": f"{a.vision} + {kind}"}
        for s in imp.EVAL_SPLITS:
            rows = t["rows"][s]
            Xs, ys, expr, slot = features(rows, t, words, names, crops)
            row[s] = picks(model.predict_proba(Xs)[:, 1], expr, slot, len(rows)) == slot[ys]
        result.append((row, (time.time() - start) / 60))
    return result


def run_stack(a, t):
    from sklearn.model_selection import GroupKFold
    logs = []
    for m in a.members:
        with np.load(base.DATASET_DIR / m) as z:
            logs.append({s: np.log(z[s].astype(np.float32) + 1e-4) for s in imp.EVAL_SPLITS})
    data = {s: stack_features(s, t["rows"][s], t, logs) for s in imp.EVAL_SPLITS}
    X, y, expr, slot, image = data["val"]
    result = []
    for kind in a.models:
        start, held_out = time.time(), np.zeros(len(X))
        small = {"XGBoost": {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05}, "Random forest": {"min_samples_leaf": 20}}[kind]
        for fit, test in GroupKFold(5).split(X, groups=image[expr]):      # whole images are held out
            held_out[test] = make(kind).set_params(**small).fit(X[fit], y[fit]).predict_proba(X[test])[:, 1]
        row = {"Model": f"stack + {kind}", "val": picks(held_out, expr, slot, len(image)) == slot[y]}
        model = make(kind).set_params(**small).fit(X, y)
        for s in ("testA", "testB"):
            Xs, ys, e, k, im = data[s]
            row[s] = picks(model.predict_proba(Xs)[:, 1], e, k, len(im)) == k[ys]
        result.append((row, (time.time() - start) / 60))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("train", "stack"))
    ap.add_argument("--vision", default="none", choices=list(imp.VISION))
    ap.add_argument("--models", nargs="+", default=["XGBoost", "Random forest"], choices=("XGBoost", "Random forest"))
    ap.add_argument("--members", nargs="+", default=fusion.DEFAULT, help="saved scores used by stack")
    ap.add_argument("--quick", action="store_true", help="small subset; results are not for the paper")
    a = ap.parse_args()
    t = imp.load_tables(a.quick and a.mode == "train")
    images = np.array([r["image_id"] for s in ("testA", "testB") for r in t["rows"][s]])
    table = []
    for row, minutes in (run_train if a.mode == "train" else run_stack)(a, t):
        pooled = np.concatenate([row["testA"], row["testB"]])
        low, high = fusion.image_bootstrap(pooled, images)
        table.append({"Model": row["Model"], **{f"{s} acc (%)": round(100 * row[s].mean(), 2) for s in imp.EVAL_SPLITS},
                      "test A+B pooled (%)": round(100 * pooled.mean(), 2), "95% low": round(low, 2), "95% high": round(high, 2),
                      "Minutes": round(minutes, 1)})
        print(table[-1], flush=True)
    name = f"Tree_results_{a.mode}{'' if a.mode == 'stack' else '_' + a.vision}{'_quick' if a.quick else ''}.csv"
    pd.DataFrame(table).to_csv(base.DATASET_DIR / name, index=False)
    print(f"Saved {name}. In stack mode, the val column is cross-validated inside val.")


if __name__ == "__main__":
    main()
