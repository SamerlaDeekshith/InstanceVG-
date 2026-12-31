#!/usr/bin/env python3
"""Prepare local data files needed to run both InstanceVG pipelines.

What it does:
  1. Loads repo-root `.env` if present.
  2. Creates `Dataset/instances.json` by decompressing `refcoco/instances.json.gz`
     if it is missing (the 120 MB file is not committed to GitHub).
  3. Ensures `Dataset/refcoco_records.json` exists (copies the root copy).
  4. Prepares `InstanceVG/data/processed/refcoco_records.json` and
     `InstanceVG/data/annotations/instances.json` for the InstanceVG project
     (hardlink when possible, copy otherwise).
  5. Optionally runs the Hugging Face image download and/or the Google Drive
     oversized-feature-cache download.
  6. Finds the COCO train2014 JPG folder and prints recommended .env entries.

Typical use:
    python scripts/bootstrap_dataset.py
    python scripts/bootstrap_dataset.py --download-images
    python scripts/bootstrap_dataset.py --download-drive
    python scripts/bootstrap_dataset.py --images "D:\\data\\train2014"
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from _repo_env import find_image_dir, load_env, resolve_path  # noqa: E402


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def ensure_file_with_copy(src: Path, dst: Path, label: str) -> None:
    if dst.exists():
        print(f"[ok] {label}: {dst}")
        return
    if not src.is_file():
        raise FileNotFoundError(f"Cannot create {dst}: source missing: {src}")
    link_or_copy(src, dst)
    print(f"[ok] {label}: created {dst} from {src}")


def ensure_instances(root: Path, dataset_dir: Path) -> Path:
    target = dataset_dir / "instances.json"
    if target.is_file():
        print(f"[ok] instances.json: {target}")
        return target
    gz = root / "refcoco" / "instances.json.gz"
    if not gz.is_file():
        raise FileNotFoundError(f"Missing {gz}; cannot decompress instances.json")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print(f"[..] Decompressing {gz} -> {target}")
    with gzip.open(gz, "rb") as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    print(f"[ok] instances.json: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def run_helper(script: str, args: list[str]) -> None:
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    print("[..] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-file", default=None, help="Path to .env (default: repo-root .env)")
    parser.add_argument("--dataset-dir", default=None,
                        help="Dataset folder (default: EIVG_DATASET_DIR from .env or repo Dataset/)")
    parser.add_argument("--instancevg-dir", default=str(ROOT / "InstanceVG"),
                        help="InstanceVG project folder (default: InstanceVG/)")
    parser.add_argument("--images", default=None, help="Existing COCO train2014 image directory")
    parser.add_argument("--skip-instancevg", action="store_true",
                        help="Do not prepare InstanceVG/data/...")
    parser.add_argument("--download-images", action="store_true",
                        help="Download COCO images/annotations from Hugging Face (~13.7 GB)")
    parser.add_argument("--images-output", default=None,
                        help="Output folder for --download-images (default: ../InstanceVG Dataset)")
    parser.add_argument("--download-drive", action="store_true",
                        help="Download the omitted oversized feature caches/instances.json from Drive")
    args = parser.parse_args()

    load_env(args.env_file)

    dataset_dir = resolve_path(args.dataset_dir or os.environ.get("EIVG_DATASET_DIR", "Dataset"))
    instancevg_dir = resolve_path(args.instancevg_dir)
    print(f"Repository:   {ROOT}")
    print(f"Dataset dir:  {dataset_dir}")
    print(f"InstanceVG:   {instancevg_dir}")

    if args.download_drive:
        run_helper("download_from_drive.py", ["--dataset-dir", str(dataset_dir)])

    if args.download_images:
        images_output = Path(args.images_output) if args.images_output else ROOT.parent / "InstanceVG Dataset"
        run_helper("download_images.py", ["--output", str(images_output)])

    # --- GitHub-pipeline dataset folder (Dataset/) ---
    dataset_dir.mkdir(parents=True, exist_ok=True)
    ensure_file_with_copy(ROOT / "refcoco_records.json", dataset_dir / "refcoco_records.json",
                          "Dataset/refcoco_records.json")
    instances = ensure_instances(ROOT, dataset_dir)

    # --- InstanceVG project data folders (generated, git-ignored) ---
    if not args.skip_instancevg:
        ivg_data = instancevg_dir / "data"
        ensure_file_with_copy(ROOT / "refcoco_records.json",
                              ivg_data / "processed" / "refcoco_records.json",
                              "InstanceVG/data/processed/refcoco_records.json")
        ensure_file_with_copy(instances, ivg_data / "annotations" / "instances.json",
                              "InstanceVG/data/annotations/instances.json")

    images = find_image_dir(args.images)
    print("\n--- Summary ---")
    print(f"Dataset dir:    {dataset_dir}")
    print(f"Records:        {dataset_dir / 'refcoco_records.json'}")
    print(f"Instances:      {instances}")
    if images is not None:
        print(f"COCO images:    {images} (found)")
        print("\nRecommended .env entries (resolve to the paths above):")
        print(f"EIVG_DATASET_DIR={dataset_dir}")
        print(f"EIVG_IMAGE_DIR={images}")
        print(f"INSTANCEVG_IMAGE_DIR={images}")
        print("\nNext steps:")
        print("  python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model resnet18_bigru --quick")
        print("  (or follow AI_HANDOFF.md for full training, ensemble and InstanceVG commands)")
        return 0

    print("COCO images:    NOT FOUND")
    print("\nDownload the public COCO train2014 images from Hugging Face (~13.7 GB, needs ~20 GB free disk):")
    print(f'  "{sys.executable}" scripts/download_images.py --output "{ROOT.parent / "InstanceVG Dataset"}"')
    print("or pass --download-images to this script, or point --images / EIVG_IMAGE_DIR at an existing")
    print("folder of train2014 JPGs.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
