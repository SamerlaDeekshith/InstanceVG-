#!/usr/bin/env python3
"""Download only the 3,000 COCO images used by RefCOCO val, testA and testB.

Enough for RefCOCO_VLM_Snap.py, which does not train (about 0.5 GB instead of 13.7 GB).
The files come from the official COCO server. Files already present are skipped.

    python scripts/download_eval_images.py --output /content/train2014
    EIVG_IMAGE_DIR=/content/train2014 python scripts/run_refcoco.py RefCOCO_VLM_Snap.py
"""

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://images.cocodataset.org/train2014/{}"


def fetch(name, folder):
    target = folder / name
    if target.is_file():
        return None
    part = target.with_suffix(".part")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL.format(name), timeout=60) as r:
                part.write_bytes(r.read())
            part.replace(target)          # a half-downloaded file never looks complete
            return None
        except OSError as error:
            problem = error
    return f"{name}: {problem}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=ROOT / "Dataset" / "train2014")
    a = ap.parse_args()
    records = json.loads((ROOT / "refcoco_records.json").read_text(encoding="utf-8"))
    names = sorted({r["image_file"] for r in records if r["split"] in ("val", "testA", "testB")})
    a.output.mkdir(parents=True, exist_ok=True)
    print(f"{len(names):,} images -> {a.output}", flush=True)
    with ThreadPoolExecutor(16) as pool:
        failed = [f for f in pool.map(lambda n: fetch(n, a.output), names) if f]
    print(f"present: {len(names) - len(failed):,} | failed: {len(failed):,}")
    print("\n".join(failed[:10]))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
