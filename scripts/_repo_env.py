"""Shared environment/path helpers for the repository helper scripts.

Loads an optional `.env` from the repository root (without overriding variables
that are already set in the process environment) and provides repository-relative
path resolution plus COCO image-folder auto-detection.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DEFAULT_ENV = ROOT / ".env"

# Candidate image directories, relative to the repository root or its parent.
_IMAGE_RELATIVE_CANDIDATES = (
    "Dataset/train2014",
    "Dataset/train2014-001/train2014",
    "train2014-001/train2014",
    "Dataset/train2014/train2014",
)
_SIBLING_DATASET_NAMES = (
    "InstanceVG Dataset",
    "Instance VG Dataset",
    "InstanceVG_data",
)


def load_env(path: str | os.PathLike | None = None) -> bool:
    """Load KEY=VALUE pairs from a .env file. Returns True if the file existed."""
    env_path = Path(path) if path else DEFAULT_ENV
    if not env_path.is_file():
        return False

    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
        return True
    except Exception:
        # Fallback parser so helpers work before python-dotenv is installed.
        pass

    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
    return True


def resolve_path(value: str | os.PathLike) -> Path:
    """Resolve a path from .env/CLI; relative paths are relative to the repo root."""
    p = Path(os.path.expandvars(str(value))).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


def _has_jpgs(folder: Path) -> bool:
    try:
        if not folder.is_dir():
            return False
        return next(folder.glob("*.jpg"), None) is not None
    except OSError:
        return False


def find_image_dir(extra: str | os.PathLike | None = None) -> Path | None:
    """Locate a COCO train2014 image folder containing JPG files."""
    candidates: list[Path] = []
    if extra:
        candidates.append(resolve_path(extra))

    for key in ("EIVG_IMAGE_DIR", "INSTANCEVG_IMAGE_DIR"):
        value = os.environ.get(key)
        if value:
            candidates.append(resolve_path(value))

    for rel in _IMAGE_RELATIVE_CANDIDATES:
        candidates.append((ROOT / rel).resolve())

    for name in _SIBLING_DATASET_NAMES:
        base = ROOT.parent / name
        for sub in (
            "train2014",
            "train2014-001/train2014",
            "train2014/train2014",
            "train2014-001",
        ):
            candidates.append((base / sub).resolve())

    for candidate in candidates:
        if _has_jpgs(candidate):
            return candidate
    return None
