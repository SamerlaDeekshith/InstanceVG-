#!/usr/bin/env python3
"""Run one of the RefCOCO scripts with repo-local .env and auto-detected paths.

The original RefCOCO_*.py scripts read EIVG_DATASET_DIR / EIVG_IMAGE_DIR directly
from the process environment. This thin wrapper:

  * loads `.env` from the repository root (if present),
  * defaults EIVG_DATASET_DIR to the repo's `Dataset/` folder,
  * auto-detects the COCO train2014 image directory (or uses EIVG_IMAGE_DIR),
  * runs the chosen script from the `scripts/` folder so sibling imports and
    `yolo26n.pt` work as expected.

Examples:
    python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model resnet18_bigru --quick
    python scripts/run_refcoco.py RefCOCO_Run_Hybrid_Models.py --model resnet18_bigru
    python scripts/run_refcoco.py RefCOCO_Run_YOLO26n.py --quick
    python scripts/run_refcoco.py RefCOCO_Ensemble.py
    python scripts/run_refcoco.py RefCOCO_Improved.py --vision none
    python scripts/run_refcoco.py RefCOCO_Fusion.py
    python scripts/run_refcoco.py RefCOCO_FineTune_Backbone.py --model resnet18_bigru --quick

Any arguments after the script name are passed through unchanged.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from _repo_env import find_image_dir, load_env, resolve_path  # noqa: E402

# RefCOCO_Improved.py only opens the images to build a feature cache that is missing.
NO_IMAGES_NEEDED = {"RefCOCO_Ensemble.py", "RefCOCO_Fusion.py", "RefCOCO_Improved.py", "RefCOCO_Tree_Models.py"}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0

    load_env()

    dataset_dir = resolve_path(os.environ.get("EIVG_DATASET_DIR", "Dataset"))
    os.environ["EIVG_DATASET_DIR"] = str(dataset_dir)

    for key in ("EIVG_CACHE_DIR", "EIVG_FT_CACHE"):
        if os.environ.get(key):
            os.environ[key] = str(resolve_path(os.environ[key]))

    requested = sys.argv[1]
    target = Path(requested)
    if not target.is_file():
        target = SCRIPTS / requested
    if not target.is_file():
        print(f"Script not found: {requested}\nLooked in {SCRIPTS}", file=sys.stderr)
        return 2
    target = target.resolve()

    if not (dataset_dir / "refcoco_records.json").is_file() or not any(dataset_dir.rglob("instances.json")):
        print(
            "Dataset files are missing under EIVG_DATASET_DIR="
            f"{dataset_dir}\n"
            "Run `python scripts/bootstrap_dataset.py` first to unpack instances.json "
            "and prepare the dataset folders.",
            file=sys.stderr,
        )
        return 1

    images = find_image_dir()
    if images is None:
        if target.name in NO_IMAGES_NEEDED:
            # These use cached features, saved predictions and instances.json metadata only.
            print(f"[run_refcoco] COCO images not found; continuing because {target.name} "
                  "does not need the JPG files.", file=sys.stderr)
        else:
            print(
                "COCO train2014 images not found. Download them from Hugging Face:\n"
                f'  "{sys.executable}" scripts/download_images.py --output "{ROOT.parent / "InstanceVG Dataset"}"\n'
                "or set EIVG_IMAGE_DIR in .env / pass it in the environment.",
                file=sys.stderr,
            )
            return 1
    else:
        os.environ["EIVG_IMAGE_DIR"] = str(images)

    # Run from scripts/ so relative weight paths such as yolo26n.pt resolve.
    os.chdir(SCRIPTS)
    sys.argv = [str(target), *sys.argv[2:]]
    runpy.run_path(str(target), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
