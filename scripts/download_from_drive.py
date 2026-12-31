#!/usr/bin/env python3
"""Download the oversized Drive files that are not committed to GitHub.

GitHub rejects files over 100 MB, so these nine files from the public Drive
folder are intentionally omitted from the repository:

  * 8 large Dataset/feature_cache/*.pt files (114 MB - 1.9 GB each)
  * Dataset/instances.json (120 MB; identical to refcoco/instances.json.gz)

The feature caches are also regenerated automatically by the training scripts,
and instances.json can be produced by `python scripts/bootstrap_dataset.py`
without downloading anything. This helper is mainly useful for running
RefCOCO_Ensemble.py without the COCO images or for avoiding recomputation.

Usage:
    python scripts/download_from_drive.py
    python scripts/download_from_drive.py --list
    python scripts/download_from_drive.py --force
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from _repo_env import load_env, resolve_path  # noqa: E402

DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1xXR3vxuU6xmUpgmqYInC2yvBymfBbJEi?usp=sharing"

# target relative to Dataset/ -> (Google Drive file id, exact size in bytes)
FILES: dict[str, tuple[str, int]] = {
    "feature_cache/cand_feats_bf16_efficientnet_b0_160.pt": (
        "1KNqTZ3c88i03bfYN8nf_UrnYt-miRkGi", 555016005),
    "feature_cache/cand_feats_bf16_mobilenetv4_conv_small_e2400_r224_in1k_160.pt": (
        "1S-I2qSNxsFWwXWNjCoWf66WbRAVdQvQ8", 555016317),
    "feature_cache/cand_feats_bf16_mobilenetv4_conv_small_e2400_r224_in1k_160_quick.pt": (
        "12fyl60eVXDVK4tyI1mhOumliECxg8Gzi", 113979437),
    "feature_cache/cand_feats_bf16_resnet18_160.pt": (
        "1wTNHhw8O0bLsLYikawE5R8xA6Fxj4iJ9", 222064909),
    "feature_cache/cand_feats_bf16_yolo26n_160.pt": (
        "1uU6yoGNmQFEzaxl9tjHtY8S_PaMc37FT", 444032261),
    "feature_cache/cand_feats_mobilenetv4_conv_small_e2400_r224_in1k_160_quick.pt": (
        "1w1ekfvOALtYz4T451wHZAtKjczGC9-T1", 113979397),
    "feature_cache/text_feats_bf16_distilbert_base_uncased_16.pt": (
        "12eup3lUU3hrEAq7QOXrU7fqlRZH3F_GS", 1888073341),
    "feature_cache/text_feats_bf16_google_mobilebert_uncased_16.pt": (
        "1z4TmfJHGlkcVr582Mocez67TXfi2CxWe", 1259976333),
    "instances.json": (
        "1KsAidh_RI33s_rqVJczhF2BWm2BhMdyt", 120213916),
}


def main() -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", default=None,
                        help="Destination Dataset folder (default: EIVG_DATASET_DIR or repo Dataset/)")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--force", action="store_true", help="Re-download files even if already present")
    parser.add_argument("--list", action="store_true", help="List files, sizes and local status, then exit")
    args = parser.parse_args()

    if args.env_file:
        load_env(args.env_file)

    dataset_dir = resolve_path(args.dataset_dir or os.environ.get("EIVG_DATASET_DIR", "Dataset"))
    print(f"Drive folder: {DRIVE_FOLDER_URL}")
    print(f"Dataset dir:  {dataset_dir}")

    if args.list:
        for rel, (_, size) in FILES.items():
            target = dataset_dir / rel
            status = "present" if target.is_file() else "missing"
            print(f"  {size / 1e6:8.1f} MB  [{status:7s}]  {rel}")
        return 0

    try:
        import gdown
    except ImportError:
        print("gdown is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 2

    failures = 0
    for rel, (file_id, expected_size) in FILES.items():
        target = dataset_dir / rel
        if target.is_file() and not args.force:
            actual = target.stat().st_size
            if actual == expected_size:
                print(f"[skip] {rel} (already present, {actual / 1e6:.1f} MB)")
                continue
            print(f"[warn] {rel} has size {actual}, expected {expected_size}; re-downloading")
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n[..] Downloading {rel} ({expected_size / 1e6:.1f} MB)")
        try:
            gdown.download(id=file_id, output=str(target), quiet=False, resume=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {rel}: {exc}", file=sys.stderr)
            failures += 1
            continue
        if not target.is_file():
            print(f"[error] {rel}: download did not produce {target}", file=sys.stderr)
            failures += 1
            continue
        actual = target.stat().st_size
        if actual != expected_size:
            print(f"[error] {rel}: size {actual} != expected {expected_size}", file=sys.stderr)
            failures += 1
        else:
            print(f"[ok] {rel} ({actual / 1e6:.1f} MB)")

    if failures:
        print(f"\n{failures} file(s) failed. Re-run to resume; see errors above.", file=sys.stderr)
        return 1
    print("\nAll omitted Drive files are present under", dataset_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
