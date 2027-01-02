"""
Combine saved predictions of several candidate-selection models (no training, no GPU)
-------------------------------------------------------------------------------------
Reads <Dataset>/*.npz files holding the probability of every candidate for val, testA
and testB (FT_probs_*.npz from RefCOCO_FineTune_Backbone.py, Improved_probs_*.npz from
RefCOCO_Improved.py) and mixes their log-probabilities.

Honest use: the mixing weights are chosen on VAL only. testA/testB are read once, with
those weights. Confidence intervals resample IMAGES, because expressions of the same image
are not independent. A fused result runs every member model for each query, so report it
as the accuracy-oriented result next to the parameter count, not as the smallest model.

    python scripts/run_refcoco.py RefCOCO_Fusion.py                 # default members
    python scripts/run_refcoco.py RefCOCO_Fusion.py --members A.npz B.npz --out name
"""

import argparse
import itertools
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = Path(os.environ.get("EIVG_DATASET_DIR", Path(__file__).resolve().parents[1] / "Dataset"))
SPLITS = ("val", "testA", "testB")
DEFAULT = ["FT_probs_resnet18_bigru.npz", "FT_probs_efficientnet_distilbert.npz",
           "Improved_probs_none__BiGRU__improved__s42.npz"]


def load_targets():
    records = json.loads((DATASET / "refcoco_records.json").read_text(encoding="utf-8"))
    anns = defaultdict(list)
    for a in json.loads((DATASET / "instances.json").read_text(encoding="utf-8"))["annotations"]:
        anns[a["image_id"]].append(a["id"])
    place = {i: {ann: k for k, ann in enumerate(sorted(ids))} for i, ids in anns.items()}
    rows = {s: [r for r in records if r["split"] == s] for s in SPLITS}
    return ({s: np.array([place[r["image_id"]][r["annotation_id"]] for r in rows[s]]) for s in SPLITS},
            {s: np.array([r["image_id"] for r in rows[s]]) for s in SPLITS})


def weight_grid(n, step=0.1):
    k = round(1 / step)
    return [np.array(c) / k for c in itertools.product(range(k + 1), repeat=n) if sum(c) == k]


def mix(logs, w):
    return sum(x * l for x, l in zip(w, logs))


def image_bootstrap(values, images, n=2000):
    """95% interval of the mean, resampling whole images."""
    _, group = np.unique(images, return_inverse=True)
    total, size = np.bincount(group, values), np.bincount(group)
    pick = np.random.default_rng(0).integers(0, len(size), (n, len(size)))
    return np.percentile(100 * total[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", default=DEFAULT)
    ap.add_argument("--out", default="Fusion_results.csv")
    a = ap.parse_args()
    missing = [m for m in a.members if not (DATASET / m).is_file()]
    if missing:
        raise SystemExit(f"Missing in {DATASET}: {', '.join(missing)}\nFT_probs_* come from RefCOCO_FineTune_Backbone.py, "
                         "Improved_probs_* from RefCOCO_Improved.py and VLM_probs_* from RefCOCO_VLM_Snap.py.")
    target, images = load_targets()
    logs = {}
    for m in a.members:
        with np.load(DATASET / m) as z:
            logs[m] = {s: np.log(z[s].astype(np.float32) + 1e-4) for s in SPLITS}
        for s in SPLITS:
            assert len(logs[m][s]) == len(target[s]), f"{m}: {s} has a different number of rows"
    test_images = np.concatenate([images["testA"], images["testB"]])

    def right(members, w):
        return {s: mix([logs[m][s] for m in members], w).argmax(1) == target[s] for s in SPLITS}

    table, hits = [], {}
    for size in range(1, len(a.members) + 1):
        for members in itertools.combinations(a.members, size):
            w = max(weight_grid(size), key=lambda w: (right(members, w)["val"].mean(), -np.ptp(w))) if size > 1 else [1.0]
            ok = right(members, w)
            pooled = np.concatenate([ok["testA"], ok["testB"]])
            low, high = image_bootstrap(pooled, test_images)
            short = [m.replace(".npz", "").replace("FT_probs_", "ft:").replace("Improved_probs_", "") for m in members]
            hits[members] = pooled
            table.append({"Members": " + ".join(short), "Weights (from val)": "/".join(f"{x:.1f}" for x in w),
                          **{f"{s} acc (%)": round(100 * ok[s].mean(), 2) for s in SPLITS},
                          "test A+B pooled (%)": round(100 * pooled.mean(), 2), "95% low": round(low, 2), "95% high": round(high, 2)})
    df = pd.DataFrame(table)
    df.to_csv(DATASET / a.out, index=False)
    print(df.to_string(index=False))
    everything = tuple(a.members)
    print("\nGain of the full combination on test A+B, with a 95% interval over images:")
    for m in a.members:
        gain = hits[everything].astype(float) - hits[(m,)]
        low, high = image_bootstrap(gain, test_images)
        print(f"  over {m}: {100 * gain.mean():+.2f} points [{low:+.2f}, {high:+.2f}]")


if __name__ == "__main__":
    main()
