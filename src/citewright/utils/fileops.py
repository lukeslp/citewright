"""
Collision-safe file helpers shared by the PDF and media renamers.

The rules: never replace an existing file, never let two files in one run
claim the same new name, and make the dry-run preview pick the same names a
real run would.
"""

import os
from pathlib import Path
from typing import Iterable, List, Set


def same_file(a: Path, b: Path) -> bool:
    """True if both paths exist and point at the same file (case-insensitive disks included)."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def name_key(path: Path) -> str:
    """Key used to reserve a name within one run.

    Lowercased so that names differing only by case count as the same name,
    which is what macOS and Windows disks do by default.
    """
    return str(path).lower()


def find_files(directory: Path, extensions: Iterable[str], recursive: bool = False) -> List[Path]:
    """List files in a directory whose extension matches, ignoring case (.PDF, .Pdf, .pdf)."""
    wanted = {ext.lower() for ext in extensions}
    candidates = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(p for p in candidates if p.is_file() and p.suffix.lower() in wanted)


def choose_target(desired: Path, original: Path, reserved: Set[str]) -> Path:
    """Pick a free path for ``original``, close to ``desired``.

    Adds ``_1``, ``_2`` ... when the name already exists on disk (as a
    different file) or was already claimed by another file in this run.
    """
    candidate = desired
    counter = 1
    while _is_taken(candidate, original, reserved):
        candidate = desired.with_name(f"{desired.stem}_{counter}{desired.suffix}")
        counter += 1
    return candidate


def _is_taken(candidate: Path, original: Path, reserved: Set[str]) -> bool:
    if candidate == original:
        return False
    if name_key(candidate) in reserved:
        return True
    return candidate.exists() and not same_file(candidate, original)


def safe_rename(src: Path, dst: Path) -> None:
    """Rename ``src`` to ``dst`` without ever replacing a different file.

    ``Path.rename`` silently overwrites on macOS and Linux, so check again
    right before renaming. A case-only rename of the same file is allowed.
    """
    if dst.exists() and not same_file(src, dst):
        raise FileExistsError(f"refusing to overwrite existing file: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)
