"""Download the COCO images from Hugging Face into the original dataset layout.

    pip install huggingface_hub
    python scripts/download_images.py

By default files are written to '../InstanceVG Dataset', recreating:
    train2014-001/train2014/*.jpg
    refcoco_records.json
    refcoco/instances.json
    refcoco/refs(unc).p
    refcoco/refs(google).p

The HF repo stores images in part_*/ subfolders (10,000-files-per-directory
limit); this script flattens them into train2014-001/train2014/.
"""

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_HF_REPO = "deekshith09/InstanceVG-COCO"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="HF dataset repo ID")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "InstanceVG Dataset",
        help="Destination dataset directory",
    )
    parser.add_argument("--token", default=None, help="HF token (for private datasets)")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.hf_repo} into {output} ...")
    snapshot_download(
        repo_id=args.hf_repo,
        repo_type="dataset",
        local_dir=output,
        token=args.token,
        max_workers=args.max_workers,
    )

    image_dir = output / "train2014-001" / "train2014"
    shards = sorted(p for p in image_dir.glob("part_*") if p.is_dir())
    moved = 0
    for shard in shards:
        for src in shard.iterdir():
            if src.is_file():
                dst = image_dir / src.name
                if dst.exists() and dst.stat().st_size == src.stat().st_size:
                    src.unlink()
                else:
                    shutil.move(str(src), str(dst))
                moved += 1
        shard.rmdir()
    if shards:
        print(f"Flattened {moved} images from {len(shards)} shards into {image_dir}")

    cache = output / ".cache"
    if cache.is_dir():
        shutil.rmtree(cache)

    gz = output / "refcoco" / "instances.json.gz"
    raw = output / "refcoco" / "instances.json"
    if gz.is_file() and not raw.is_file():
        with gzip.open(gz, "rb") as src, open(raw, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"Decompressed {gz.name} -> {raw.name}")

    records = output / "refcoco_records.json"
    if records.is_file():
        data = json.loads(records.read_text(encoding="utf-8"))
        files = {r["image_file"] for r in data}
        missing = [f for f in sorted(files) if not (image_dir / f).is_file()]
        print(f"Verified {len(files) - len(missing)}/{len(files)} referenced images")
        if missing:
            print(f"Missing {len(missing)} images, e.g. {missing[:5]}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
