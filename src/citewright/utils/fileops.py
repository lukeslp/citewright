"""
Collision-safe file helpers shared by the PDF and media renamers.

The rules: never replace an existing file, never let two files in one run
claim the same new name, and make the dry-run preview pick the same names a
real run would.
"""

import os
from pathlib import Path
from typing import Iterable, List, Set

# Characters that must never appear in a generated filename
_FORBIDDEN = {"/", "\\", "\0"} | {sep for sep in (os.sep, os.altsep) if sep}
MAX_FILENAME_BYTES = 255


class UnsafeFilenameError(ValueError):
    """A generated name would be hidden, empty, or point outside the file's folder."""


def is_safe_filename(name: str) -> bool:
    """True for a plain, visible filename: no separators, no NUL, no leading dot."""
    return (
        bool(name)
        and not name.startswith(".")
        and not any(ch in name for ch in _FORBIDDEN)
    )


def target_in_same_folder(original: Path, filename: str) -> Path:
    """Path for ``filename`` next to ``original``; raises if it would land anywhere else."""
    if not is_safe_filename(filename):
        raise UnsafeFilenameError(f"refusing unsafe filename {filename!r}")
    target = original.parent / filename
    if target.parent.resolve() != original.parent.resolve():
        raise UnsafeFilenameError(f"refusing to move {original.name} out of its folder")
    return target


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
        suffix = f"_{counter}{desired.suffix}"
        stem_budget = MAX_FILENAME_BYTES - len(suffix.encode("utf-8"))
        if stem_budget < 1:
            raise UnsafeFilenameError(f"no usable filename for {original.name}")
        stem = desired.stem.encode("utf-8")[:stem_budget].decode("utf-8", errors="ignore")
        candidate = desired.with_name(f"{stem}{suffix}")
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
    Renames never leave the folder (this also covers undo from a log file).
    """
    if dst.name in ("", ".", "..") or dst.parent.resolve() != src.parent.resolve():
        raise UnsafeFilenameError(f"refusing to move {src} to {dst}")
    if dst.exists() and not same_file(src, dst):
        raise FileExistsError(f"refusing to overwrite existing file: {dst}")
    src.rename(dst)
