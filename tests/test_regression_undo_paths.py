import json
from pathlib import Path

import pytest

from citewright import media_renamer, pdf_renamer
from tests.first_pass_helpers import isolated_first_pass, run, sample_jpeg, without_title_matches


@pytest.mark.parametrize("command", ["pdf", "media"])
def test_relative_rename_is_logged_and_undone_in_its_original_directory(
    tmp_path, monkeypatch, pdf, sample_jpeg, without_title_matches, command
):
    original_dir = tmp_path / "A"
    other_dir = tmp_path / "B"
    original_dir.mkdir()
    other_dir.mkdir()
    if command == "pdf":
        original = pdf(original_dir / "download.pdf", title="Ocean Study")
        new_name = "ocean_study.pdf"
        log = pdf_renamer.RENAME_LOG_FILE
    else:
        original = sample_jpeg(original_dir / "download.jpg")
        new_name = "20180704_test_camera_64x48.jpg"
        log = media_renamer.MEDIA_LOG_FILE
    contents = original.read_bytes()
    unrelated = other_dir / new_name
    unrelated.write_bytes(b"unrelated bytes")

    monkeypatch.chdir(original_dir)
    assert run(command, original.name, "--execute").exit_code == 0
    logged, = json.loads(log.read_text())["operations"]
    monkeypatch.chdir(other_dir)
    assert "undid 1" in run("undo").output
    assert unrelated.exists() and unrelated.read_bytes() == b"unrelated bytes"
    assert not (other_dir / original.name).exists()
    assert original.read_bytes() == contents
    assert not (original_dir / new_name).exists()
    assert logged["original_path"] == str(original_dir.resolve() / original.name)
    assert logged["new_path"] == str(original_dir.resolve() / new_name)

    assert run(command, str(original), "--execute").exit_code == 0
    assert "undid 1" in run("undo").output
    assert original.read_bytes() == contents


@pytest.mark.parametrize("relative_field", ["both", "original_path", "new_path"])
def test_legacy_relative_paths_are_reported_without_guessing_the_directory(
    tmp_path, monkeypatch, relative_field
):
    monkeypatch.chdir(tmp_path)
    new = tmp_path / "ocean_study.pdf"
    original = tmp_path / "download.pdf"
    new.write_bytes(b"unrelated bytes")
    entry = {
        "original_path": str(original), "new_path": str(new), "executed": True,
    }
    for field in ("original_path", "new_path"):
        if relative_field in (field, "both"):
            entry[field] = Path(entry[field]).name
    log = pdf_renamer.RENAME_LOG_FILE
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"operations": [entry]}))

    result = run("undo")

    assert result.exit_code == 0
    assert "relative paths in the undo log" in result.output
    assert not original.exists()
    assert new.read_bytes() == b"unrelated bytes"
