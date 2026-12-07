#!/usr/bin/env python3
"""Package a clean, turnkey release archive for companion-core."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.5.0"
INCLUDE_FILES = [
    "README.md",
    "pyproject.toml",
    ".env.example",
    "run.py",
    "start.sh",
    "start.bat",
]
INCLUDE_DIRS = [
    "arduino",
    "configs",
    "src",
    "demo",
    "docs",
]
SKIP_PARTS = {"__pycache__", ".DS_Store", ".pytest_cache"}


def build_release() -> Path:
    dist_dir = ROOT / "dist"
    dist_dir.mkdir(exist_ok=True)
    archive_name = f"companion-core-v{VERSION}-release.zip"
    out_path = dist_dir / archive_name
    prefix = f"companion-core-v{VERSION}"

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in INCLUDE_FILES:
            fp = ROOT / rel
            if fp.is_file():
                zf.write(fp, f"{prefix}/{rel}")
        for d in INCLUDE_DIRS:
            base = ROOT / d
            for fp in sorted(base.rglob("*")):
                if not fp.is_file():
                    continue
                if any(part in SKIP_PARTS for part in fp.parts) or fp.suffix in {".pyc", ".pyo"}:
                    continue
                rel = fp.relative_to(ROOT).as_posix()
                zf.write(fp, f"{prefix}/{rel}")

    return out_path


if __name__ == "__main__":
    archive = build_release()
    size_kb = archive.stat().st_size / 1024.0
    print(f"Built release archive: {archive} ({size_kb:.1f} KB)")
