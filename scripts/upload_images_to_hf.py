"""Upload the COCO images (and optionally annotations) to a Hugging Face dataset repo.

Run once from the machine that has the local 'InstanceVG Dataset' folder:

    pip install huggingface_hub
    hf auth login            # or set HF_TOKEN
    python scripts/upload_images_to_hf.py

Uploads in small commits and skips files already present in the HF repo, so it
can be interrupted and resumed safely.
"""

import argparse
import gzip
import os
import shutil
import sys
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

DEFAULT_HF_REPO = "SamerlaDeekshith/InstanceVG-COCO"
ANNOTATIONS = [
    "refcoco_records.json",
    "refcoco/instances.json.gz",
    "refcoco/refs(unc).p",
    "refcoco/refs(google).p",
]
DATASET_CARD = """---
license: other
license_name: coco-and-flickr
license_link: https://cocodataset.org/#termsofuse
task_categories:
- visual-grounding
- object-detection
pretty_name: InstanceVG COCO / RefCOCO images
---

# InstanceVG COCO images

COCO train2014 images and RefCOCO annotations used by the InstanceVG project.

- `train2014-001/train2014/`: 82,783 COCO train2014 JPG images (~13.7 GB)
- `refcoco_records.json`: 142,210 referring-expression records
- `refcoco/instances.json.gz`: gzipped COCO-format instances (19,994 images, 196,771 annotations, 80 categories)
- `refcoco/refs(unc).p`, `refcoco/refs(google).p`: RefCOCO refs

Images are Flickr-licensed (see the `licenses` field of `instances.json`);
annotations are CC BY 4.0. See https://cocodataset.org/#termsofuse.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "InstanceVG Dataset",
        help="Local folder containing train2014-001/ and refcoco_records.json",
    )
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="HF dataset repo ID")
    parser.add_argument("--token", default=None, help="HF token (default: HF_TOKEN or cached login)")
    parser.add_argument("--batch-size", type=int, default=500, help="Files per commit")
    parser.add_argument("--private", action="store_true", help="Create a private HF dataset repo")
    parser.add_argument("--skip-annotations", action="store_true", help="Upload only the JPG images")
    parser.add_argument("--dry-run", action="store_true", help="List what would be uploaded")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    image_dir = dataset_dir / "train2014-001" / "train2014"
    if not image_dir.is_dir():
        print(f"Image folder not found: {image_dir}", file=sys.stderr)
        return 1

    images = sorted(image_dir.glob("*.jpg"))
    print(f"Found {len(images)} JPG images in {image_dir}")

    items: list[tuple[Path, str]] = [(p, f"train2014-001/train2014/{p.name}") for p in images]
    if not args.skip_annotations:
        gz_target = dataset_dir / "refcoco" / "instances.json.gz"
        raw_instances = gz_target.with_suffix("")
        if not gz_target.is_file() and raw_instances.is_file():
            print(f"Compressing {raw_instances.name} -> {gz_target.name} for upload")
            with open(raw_instances, "rb") as src, gzip.open(gz_target, "wb", compresslevel=6) as dst:
                shutil.copyfileobj(src, dst)
        for rel in ANNOTATIONS:
            local = dataset_dir / rel
            if not local.is_file():
                print(f"Missing annotation: {local}", file=sys.stderr)
                return 1
            items.append((local, rel))
        items.append((None, "README.md"))  # in-memory dataset card

    if args.dry_run:
        total_mb = sum(p.stat().st_size for p, _ in items if p is not None) / 1e6
        print(f"Dry run: {len(items)} files ({total_mb:.1f} MB) to {args.hf_repo}")
        return 0

    token = args.token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.hf_repo,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )
    existing = set(api.list_repo_files(args.hf_repo, repo_type="dataset"))
    pending = [(p, repo_path) for p, repo_path in items if repo_path not in existing]
    print(f"Skipping {len(items) - len(pending)} already-present files; {len(pending)} remaining")

    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        ops = []
        for local, repo_path in batch:
            content = DATASET_CARD.encode("utf-8") if local is None else local
            ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=content))
        for attempt in range(1, 4):
            try:
                api.create_commit(
                    repo_id=args.hf_repo,
                    operations=ops,
                    commit_message=f"Upload batch {start // args.batch_size + 1} ({len(batch)} files)",
                    repo_type="dataset",
                    num_threads=8,
                )
                break
            except Exception as exc:  # network hiccup or transient HF error
                print(f"Batch {start}: attempt {attempt} failed: {exc}", file=sys.stderr)
                if attempt == 3:
                    raise
                time.sleep(5 * attempt)
        done = min(start + args.batch_size, len(pending))
        print(f"Progress: {done}/{len(pending)} files committed", flush=True)

    print(f"Done. Dataset available at https://huggingface.co/datasets/{args.hf_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
