from datetime import datetime
from unittest.mock import Mock

import pytest

from citewright import media_renamer, pdf_renamer
from citewright.pdf_renamer import PDFRenamer
from citewright.utils.fileops import safe_rename
from tests.first_pass_helpers import isolated_first_pass, run, sample_jpeg as jpeg, without_title_matches

pytestmark = pytest.mark.usefixtures("without_title_matches")


def names(directory):
    return sorted(p.name for p in directory.iterdir())


def test_preview_and_real_run_pick_the_same_distinct_names(tmp_path, pdf):
    a = pdf(tmp_path / "a.pdf", text="Paper A", title="Same Title Here", author="Jane Smith")
    b = pdf(tmp_path / "b.pdf", text="Paper B", title="Same Title Here", author="Jane Smith")
    original_contents = [a.read_bytes(), b.read_bytes()]

    preview = [op.new_path.name for op in PDFRenamer().process_directory(tmp_path, dry_run=True)]
    assert preview == ["smith_same_title_here.pdf", "smith_same_title_here_1.pdf"]
    assert names(tmp_path) == ["a.pdf", "b.pdf"]

    done = [op.new_path.name for op in PDFRenamer().process_directory(tmp_path, dry_run=False)]
    assert done == preview
    assert names(tmp_path) == preview
    assert [(tmp_path / name).read_bytes() for name in done] == original_contents



def test_existing_file_with_the_target_name_is_never_replaced(tmp_path, pdf):
    original = pdf(tmp_path / "download.pdf", title="Same Title Here", author="Jane Smith")
    contents = original.read_bytes()
    (tmp_path / "smith_same_title_here.pdf").write_text("keep me")

    PDFRenamer().process_directory(tmp_path, dry_run=False)

    assert (tmp_path / "smith_same_title_here.pdf").read_text() == "keep me"
    assert (tmp_path / "smith_same_title_here_1.pdf").read_bytes() == contents
    assert not original.exists()



def test_names_differing_only_in_case_are_reserved_for_the_run(tmp_path, pdf):
    first = pdf(tmp_path / "SMITH_SHARED_TARGET.PDF", title="Earlier Paper", author="Jane Smith")
    second = pdf(tmp_path / "z.pdf", title="Shared Target", author="Jane Smith")
    contents = [first.read_bytes(), second.read_bytes()]
    expected = ["smith_earlier_paper.pdf", "smith_shared_target_1.pdf"]

    preview = PDFRenamer().process_directory(tmp_path)
    assert [op.new_path.name for op in preview] == expected
    assert names(tmp_path) == ["SMITH_SHARED_TARGET.PDF", "z.pdf"]
    done = PDFRenamer().process_directory(tmp_path, dry_run=False)
    assert [op.new_path.name for op in done] == expected
    assert [op.new_path.read_bytes() for op in done] == contents


def test_an_already_formatted_filename_is_left_in_place(tmp_path, pdf):
    path = pdf(tmp_path / "smith_shared_target.pdf", title="Shared Target", author="Jane Smith")
    contents = path.read_bytes()
    result = run("pdf", str(tmp_path), "--execute")
    assert result.exit_code == 0
    assert "unchanged" in result.output
    assert names(tmp_path) == [path.name]
    assert path.read_bytes() == contents
    assert "No operations to undo" in run("undo").output


def test_cli_undo_steps_back_across_media_and_pdf_runs(tmp_path, pdf, jpeg, monkeypatch):
    clock = Mock(wraps=datetime)
    clock.now.return_value = datetime(2020, 1, 1)
    monkeypatch.setattr(pdf_renamer, "datetime", clock)
    monkeypatch.setattr(media_renamer, "datetime", clock)
    original_pdf = pdf(tmp_path / "Paper Draft.PDF", title="Undo Test Paper", author="Ada Lovelace")
    original_photo = jpeg(tmp_path / "Holiday Photo.JPG")
    paper_bytes, photo_bytes = original_pdf.read_bytes(), original_photo.read_bytes()

    assert run("pdf", str(tmp_path), "--execute").exit_code == 0
    clock.now.return_value = datetime(2020, 1, 2)
    assert run("media", str(tmp_path), "--execute").exit_code == 0
    assert names(tmp_path) == ["20180704_test_camera_64x48.jpg", "lovelace_undo_test_paper.pdf"]

    result = run("undo")
    assert result.exit_code == 0
    assert "undid 1" in result.output
    assert names(tmp_path) == ["Holiday Photo.JPG", "lovelace_undo_test_paper.pdf"]
    assert original_photo.read_bytes() == photo_bytes

    result = run("undo")
    assert result.exit_code == 0
    assert "undid 1" in result.output
    assert names(tmp_path) == ["Holiday Photo.JPG", "Paper Draft.PDF"]
    assert original_pdf.read_bytes() == paper_bytes

    result = run("undo")
    assert result.exit_code == 0
    assert "No operations to undo" in result.output


def test_undo_restores_exact_names_and_bytes_after_a_partial_failure(tmp_path, pdf, monkeypatch):
    inputs = {
        path.name: path.read_bytes()
        for path in (
            pdf(tmp_path / "A first.PDF", text="First contents", title="First Paper"),
            pdf(tmp_path / "B second.Pdf", text="Second contents", title="Second Paper"),
            pdf(tmp_path / "C third.pdf", text="Third contents", title="Third Paper"),
        )
    }

    def rename(src, dst):
        if src.name == "B second.Pdf":
            raise PermissionError("test: rename denied")
        safe_rename(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(pdf_renamer, "safe_rename", rename)
        result = run("pdf", str(tmp_path), "--execute")

    assert result.exit_code == 0
    assert "rename denied" in result.output
    assert names(tmp_path) == ["B second.Pdf", "first_paper.pdf", "third_paper.pdf"]
    assert (tmp_path / "B second.Pdf").read_bytes() == inputs["B second.Pdf"]
    assert (tmp_path / "first_paper.pdf").read_bytes() == inputs["A first.PDF"]
    assert (tmp_path / "third_paper.pdf").read_bytes() == inputs["C third.pdf"]

    result = run("undo")
    assert result.exit_code == 0
    assert "undid 2" in result.output
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == inputs


@pytest.mark.parametrize("change", ["move", "delete"])
def test_undo_reports_an_unavailable_file_and_restores_the_rest(tmp_path, pdf, change):
    unavailable = pdf(tmp_path / "A.pdf", title="Missing Paper")
    restorable = pdf(tmp_path / "B.pdf", title="Other Paper")
    unavailable_bytes = unavailable.read_bytes()
    restorable_bytes = restorable.read_bytes()
    assert run("pdf", str(tmp_path), "--execute").exit_code == 0
    new = tmp_path / "missing_paper.pdf"
    moved = tmp_path / "moved.pdf"
    if change == "move":
        new.rename(moved)
    else:
        new.unlink()

    result = run("undo")
    assert result.exit_code == 0
    assert "could not restore" in result.output
    assert "missing_paper.pdf" in result.output
    assert "undid 1" in result.output
    assert names(tmp_path) == (["B.pdf", "moved.pdf"] if change == "move" else ["B.pdf"])
    assert restorable.read_bytes() == restorable_bytes
    if change == "move":
        assert moved.read_bytes() == unavailable_bytes
