#!/usr/bin/env python3
"""Download the 9 oversized Dataset files from Hugging Face (Drive fallback).

GitHub rejects files over 100 MB, so these files are git-ignored and stored on
the Hugging Face dataset repo (`deekshith09/InstanceVG-COCO`) under `Dataset/`:

  * Dataset/instances.json (120 MB; identical to refcoco/instances.json.gz)
  * 8 large Dataset/feature_cache/*.pt files (114 MB - 1.9 GB each)

The same files are also in the public Google Drive folder, and the feature
caches are regenerated automatically by the training scripts on first run.

Usage:
    python scripts/download_oversized.py
    python scripts/download_oversized.py --list
    python scripts/download_oversized.py --source drive
    python scripts/download_oversized.py --force
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from _repo_env import load_env, resolve_path  # noqa: E402
from download_from_drive import FILES, DRIVE_FOLDER_URL  # noqa: E402

DEFAULT_HF_REPO = os.environ.get("HF_REPO", "deekshith09/InstanceVG-COCO")


def main() -> int:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", default=None,
                        help="Destination Dataset folder (default: EIVG_DATASET_DIR or repo Dataset/)")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="HF dataset repo ID")
    parser.add_argument("--token", default=None, help="HF token (only needed for private repos)")
    parser.add_argument("--source", choices=("hf", "drive"), default="hf",
                        help="hf = Hugging Face dataset (default), drive = Google Drive")
    parser.add_argument("--force", action="store_true", help="Re-download files even if already present")
    parser.add_argument("--list", action="store_true", help="List files, sizes and local status, then exit")
    args = parser.parse_args()

    if args.env_file:
        load_env(args.env_file)

    dataset_dir = resolve_path(args.dataset_dir or os.environ.get("EIVG_DATASET_DIR", "Dataset"))
    print(f"HF dataset:   https://huggingface.co/datasets/{args.hf_repo}")
    print(f"Drive mirror: {DRIVE_FOLDER_URL}")
    print(f"Dataset dir:  {dataset_dir}")

    if args.list:
        for rel, (_, size) in FILES.items():
            target = dataset_dir / rel
            status = "present" if target.is_file() else "missing"
            print(f"  {size / 1e6:8.1f} MB  [{status:7s}]  {rel}")
        return 0

    if args.source == "drive":
        from download_from_drive import main as drive_main

        argv = ["download_from_drive", "--dataset-dir", str(dataset_dir)]
        if args.force:
            argv.append("--force")
        old_argv = sys.argv
        try:
            sys.argv = argv
            return drive_main()
        finally:
            sys.argv = old_argv

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 2

    token = args.token or os.environ.get("HF_TOKEN") or None
    staging = dataset_dir / ".hf_oversized_download"
    failures = 0
    for rel, (_, expected_size) in FILES.items():
        target = dataset_dir / rel
        if target.is_file() and not args.force:
            actual = target.stat().st_size
            if actual == expected_size:
                print(f"[skip] {rel} (already present, {actual / 1e6:.1f} MB)")
                continue
            print(f"[warn] {rel} has size {actual}, expected {expected_size}; re-downloading")
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n[..] Downloading {rel} from HF ({expected_size / 1e6:.1f} MB)")
        try:
            cached = hf_hub_download(
                repo_id=args.hf_repo,
                filename=f"Dataset/{rel}",
                repo_type="dataset",
                local_dir=str(staging),
                token=token,
                force_download=args.force,
            )
            downloaded = Path(cached)
            size = downloaded.stat().st_size
            if size != expected_size:
                print(f"[error] {rel}: size {size} != expected {expected_size}", file=sys.stderr)
                failures += 1
                continue
            if target.exists():
                target.unlink()
            shutil.move(str(downloaded), str(target))
            print(f"[ok] {rel} ({size / 1e6:.1f} MB)")
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {rel}: {exc}", file=sys.stderr)
            failures += 1

    for extra in (staging / "Dataset", staging):
        try:
            if extra.is_dir():
                shutil.rmtree(extra)
        except OSError:
            pass

    if failures:
        print(f"\n{failures} file(s) failed. Re-run to resume, or use "
              f"`python scripts/download_oversized.py --source drive`.", file=sys.stderr)
        return 1
    print("\nAll omitted files are present under", dataset_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
