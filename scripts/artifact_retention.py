#!/usr/bin/env python
"""Report (and optionally delete) uncommitted scratch under ``artifacts/``.

The policy is ``docs/ARTIFACT_RETENTION.md``. ``artifacts/`` is ~104 GB locally
against a ~14 MB committed repository, and most of that is regenerable scratch:
checkpoints, logs, token caches, downloaded corpora. This script separates the
two by asking git which files are tracked, then reports the scratch by size.

``--delete`` removes only the scratch patterns the policy names, and refuses to
delete anything git tracks. It is a dry run unless ``--delete`` is passed.

Usage::

    PYTHONPATH=src python scripts/artifact_retention.py
    PYTHONPATH=src python scripts/artifact_retention.py --delete
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

#: Glob patterns that are scratch by policy. A file matching any of these is a
#: deletion candidate *only if* git does not track it.
SCRATCH_PATTERNS = (
    "**/checkpoint-*.pt",
    "**/*.pt",
    "**/*.safetensors",
    "**/*.log",
    "**/*.out",
    "**/*.npy",
    "**/kernel/**",
    "**/dataset/**",
    "**/hf/**",
    "**/corpus/**",
    "**/humaneval/**",
    "**/checkpoints/**",
    "v0-sessions/**",
)


def _tracked() -> set[Path]:
    completed = subprocess.run(
        ["git", "ls-files", "-z", "artifacts"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return {(ROOT / name).resolve() for name in completed.stdout.split("\0") if name}


def _dir_size(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and not child.is_symlink():
            try:
                total += child.stat().st_size
            except OSError:
                pass
    return total


def _human(n: int) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024 or unit == "T":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024
    return f"{n:.1f}T"


def _scratch_files(tracked: set[Path]) -> list[Path]:
    found: set[Path] = set()
    for pattern in SCRATCH_PATTERNS:
        for path in ARTIFACTS.glob(pattern):
            if path.is_file() and path.resolve() not in tracked:
                found.add(path)
    return sorted(found)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--delete",
        action="store_true",
        help="delete the scratch files (default: report only)",
    )
    args = parser.parse_args()

    if not ARTIFACTS.is_dir():
        print("no artifacts/ directory - run from the repo root")
        return 1

    tracked = _tracked()
    scratch = _scratch_files(tracked)
    scratch_bytes = sum(p.stat().st_size for p in scratch if p.exists())

    print(f"artifacts/ total:        {_human(_dir_size(ARTIFACTS))}")
    print(f"tracked by git:          {len(tracked)} files")
    print(f"scratch candidates:      {len(scratch)} files, {_human(scratch_bytes)}")
    print()
    print("largest scratch files:")
    for path in sorted(scratch, key=lambda p: p.stat().st_size, reverse=True)[:15]:
        print(f"  {_human(path.stat().st_size):>9}  {path.relative_to(ROOT)}")

    if not args.delete:
        print("\n(report only; pass --delete to remove the scratch candidates)")
        return 0

    removed = 0
    for path in scratch:
        try:
            path.unlink()
            removed += 1
        except OSError as exc:
            print(f"  could not remove {path}: {exc}")
    print(f"\nremoved {removed} scratch files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
