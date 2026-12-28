import random
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from citewright.aggregator import MetadataAggregator
from citewright.api import PaperMetadata
from citewright.media_renamer import MediaRenamer
from citewright.pdf_renamer import PDFRenamer
from citewright.utils.fileops import UnsafeFilenameError
from tests.filename_helpers import EXTENSIONS, metadata_cases
from tests.first_pass_helpers import isolated_first_pass


WINDOWS_DEVICE_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)),
}


def test_generated_names_are_idempotent_when_used_as_input():
    seed = 391024
    renamer = PDFRenamer()
    failures = []
    for original, author, year, title in metadata_cases(seed):
        metadata = PaperMetadata(title=title, authors=[author] if author else [], year=year)
        name = renamer.generate_filename(metadata, original)
        repeated = renamer.generate_filename(metadata, Path(name))
        if repeated != name:
            failures.append(((str(original), author, year, title), name, repeated))

    assert len(failures) == 0, f"seed={seed}, first (input, output, repeat)={failures[:1]!r}"


def test_generated_names_fit_a_portable_filename_component():
    seed = 725109
    renamer = PDFRenamer()
    too_long = []
    for original, author, year, title in metadata_cases(seed):
        metadata = PaperMetadata(title=title, authors=[author] if author else [], year=year)
        name = renamer.generate_filename(metadata, original)
        size = len(name.encode("utf-8"))
        # The README gives no exact limit. Use the common 255-byte component limit.
        if size > 255:
            too_long.append(((str(original), author, year, title), size))

    assert len(too_long) == 0, f"seed={seed}, first (input, bytes)={too_long[:1]!r}"


def test_generated_names_do_not_use_windows_device_names():
    seed = 410022
    rng = random.Random(seed)
    renamer = PDFRenamer()
    reserved = []
    devices = sorted(WINDOWS_DEVICE_NAMES)
    for _ in range(300):
        title = rng.choice(devices + ["valid paper", "ordinary", "🙂"])
        title = rng.choice(("", " ", "/")) + title + rng.choice((" . ", " ", "..", "'"))
        original = Path("download" + rng.choice(EXTENSIONS))
        name = renamer.generate_filename(PaperMetadata(title=title), original)
        # The README gives no platform-specific rules. Check Windows device names
        # because the filename has to work on the Windows installation in the README.
        if name.split(".", 1)[0].rstrip(" .").upper() in WINDOWS_DEVICE_NAMES:
            reserved.append(((str(original), title), name))

    assert len(reserved) == 0, f"seed={seed}, first (input, output)={reserved[:1]!r}"


def test_usable_original_name_is_a_fallback_when_metadata_cleans_to_empty():
    seed = 214035
    rng = random.Random(seed)
    renamer = PDFRenamer()
    failures = []
    for _ in range(300):
        original = Path(f"Download {rng.randrange(1000)}{rng.choice(EXTENSIONS)}")
        author = rng.choice(("", "山田", "🙂", "/..", "\x00"))
        title = rng.choice(("", "深層学習", "...", " 🎓?"))
        metadata = PaperMetadata(title=title, authors=[author], year="")
        try:
            name = renamer.generate_filename(metadata, original)
        except UnsafeFilenameError as exc:
            failures.append(((str(original), author, "", title), str(exc)))
            continue
        if not re.fullmatch(r"download_[0-9]+" + re.escape(original.suffix.lower()), name):
            failures.append(((str(original), author, "", title), name))

    assert len(failures) == 0, f"seed={seed}, first (input, result)={failures[:1]!r}"


@pytest.mark.parametrize("suffix", ["", ".PDF", ".é"])
def test_truncation_preserves_the_prefix_and_extension(suffix):
    renamer = PDFRenamer()
    metadata = PaperMetadata(title="é" * 300, authors=["Ada Lovelace"], year=2020)
    extension = suffix.lower() or ".pdf"
    prefix = "lovelace_2020_"
    title_bytes = 255 - len(prefix) - len(extension.encode("utf-8"))

    result = renamer.generate_filename(metadata, Path(f"download{suffix}"))
    assert result == prefix + "e" * title_bytes + extension
    assert len(result.encode("utf-8")) == 255


@pytest.mark.parametrize(
    "original,expected",
    [("Download 17.PDF", "download_17.pdf"), ("CoN", "con_.pdf"), ("LPT9.MD", "lpt9_.md")],
)
def test_fallback_names_remain_unchanged_when_generated_again(original, expected):
    renamer = PDFRenamer()
    metadata = PaperMetadata(title="山田", authors=["論文"])

    result = renamer.generate_filename(metadata, Path(original))
    assert result == expected
    assert renamer.generate_filename(metadata, Path(result)) == expected


def test_collision_suffix_fits_during_preview_and_rename(tmp_path, monkeypatch):
    for name in ("first.txt", "second.txt"):
        (tmp_path / name).write_text(name)
    metadata = PaperMetadata(title="a" * 300, authors=["Ada Lovelace"], year=2020)
    result = SimpleNamespace(success=True, metadata=metadata, strategy="local_metadata")
    monkeypatch.setattr(MetadataAggregator, "aggregate", lambda self, path: result)

    preview = PDFRenamer().process_directory(tmp_path)
    executed = PDFRenamer().process_directory(tmp_path, dry_run=False)

    prefix = "lovelace_2020_"
    title_bytes = 255 - len(prefix) - len(".txt")
    assert [op.new_path.name for op in preview] == [
        prefix + "a" * title_bytes + ".txt",
        prefix + "a" * (title_bytes - 2) + "_1.txt",
    ]
    assert [op.new_path for op in executed] == [op.new_path for op in preview]
    assert [op.new_path.read_text() for op in executed] == ["first.txt", "second.txt"]


@pytest.mark.parametrize("suffix", [".JPG", ".jpeg", ".webp", ".mp4"])
def test_media_long_description_fits_filename_budget(suffix):
    renamer = MediaRenamer()
    prefix = "20200102_"
    extension = suffix.lower()
    result = renamer.generate_filename(
        {"date_taken": "20200102"}, Path(f"photo{suffix}"), "é" * 300,
    )

    assert result == prefix + "e" * (255 - len(prefix) - len(extension)) + extension
    assert len(result.encode("utf-8")) == 255


@pytest.mark.parametrize("device", sorted(WINDOWS_DEVICE_NAMES))
def test_media_device_names_are_protected(device):
    renamer = MediaRenamer()
    expected = f"{device.lower()}_.jpg"

    assert renamer.generate_filename({}, Path("photo.JPG"), device) == expected
    assert renamer.generate_filename({}, Path(f"{device}.JPG")) == expected
