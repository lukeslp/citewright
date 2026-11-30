import json

import pytest

from citewright import media_renamer, pdf_renamer
from citewright.media_renamer import MediaRenamer
from citewright.pdf_renamer import PDFRenamer, RenameOperation
from citewright.utils.fileops import safe_rename


def names(directory):
    return sorted(p.name for p in directory.iterdir())


def test_uppercase_extensions_are_found(tmp_path, pdf):
    pdf(tmp_path / "235680_download.PDF", title="Uppercase extension paper", author="Ada Lovelace")
    ops = PDFRenamer().process_directory(tmp_path, dry_run=True)
    assert [op.original_path.name for op in ops] == ["235680_download.PDF"]
    assert ops[0].new_path.name == "lovelace_uppercase_extension_paper.pdf"


def test_preview_and_real_run_pick_the_same_distinct_names(tmp_path, pdf):
    pdf(tmp_path / "a.pdf", title="Same Title Here", author="Jane Smith")
    pdf(tmp_path / "b.pdf", title="Same Title Here", author="Jane Smith")

    preview = [op.new_path.name for op in PDFRenamer().process_directory(tmp_path, dry_run=True)]
    assert preview == ["smith_same_title_here.pdf", "smith_same_title_here_1.pdf"]
    assert names(tmp_path) == ["a.pdf", "b.pdf"]

    done = [op.new_path.name for op in PDFRenamer().process_directory(tmp_path, dry_run=False)]
    assert done == preview
    assert names(tmp_path) == preview


def test_existing_file_with_the_target_name_is_never_replaced(tmp_path, pdf):
    pdf(tmp_path / "download.pdf", title="Same Title Here", author="Jane Smith")
    (tmp_path / "smith_same_title_here.pdf").write_text("keep me")

    PDFRenamer().process_directory(tmp_path, dry_run=False)

    assert (tmp_path / "smith_same_title_here.pdf").read_text() == "keep me"
    assert (tmp_path / "smith_same_title_here_1.pdf").exists()
    assert not (tmp_path / "download.pdf").exists()


def test_rename_refuses_a_target_that_appeared_after_planning(tmp_path, pdf):
    src = pdf(tmp_path / "a.pdf")
    dst = tmp_path / "b.pdf"
    op = RenameOperation(src, dst, metadata=None, strategy="test", dry_run=False)
    dst.write_text("arrived late")

    assert op.execute() is False
    assert "refusing to overwrite" in op.error
    assert dst.read_text() == "arrived late"
    assert src.exists()

    with pytest.raises(FileExistsError):
        safe_rename(src, dst)


def test_single_file_rename_can_be_undone_in_a_later_run(tmp_path, pdf):
    f = pdf(tmp_path / "x.pdf", title="Single File Paper", author="Bob Jones")
    op = PDFRenamer().process_file(f, dry_run=False)
    assert op.new_path.name == "jones_single_file_paper.pdf"

    assert PDFRenamer().undo_last() == 1
    assert names(tmp_path) == ["x.pdf"]


def test_undo_reverts_only_the_latest_run(tmp_path, pdf):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    pdf(first / "a.pdf", title="First Run Paper", author="Ann One")
    pdf(second / "b.pdf", title="Second Run Paper", author="Ben Two")

    r1 = PDFRenamer()
    r1.process_directory(first, dry_run=False)
    r2 = PDFRenamer()
    r2.batch_id = r1.batch_id + "-later"  # make the ordering explicit
    r2.process_directory(second, dry_run=False)

    assert PDFRenamer().undo_last() == 1
    assert names(second) == ["b.pdf"]
    assert names(first) == ["one_first_run_paper.pdf"]

    assert PDFRenamer().undo_last() == 1
    assert names(first) == ["a.pdf"]


def test_undo_never_overwrites_a_file_that_took_the_old_name(tmp_path, pdf):
    pdf(tmp_path / "download.pdf", title="Undo Target Paper", author="Carol King")
    PDFRenamer().process_directory(tmp_path, dry_run=False)
    (tmp_path / "download.pdf").write_text("a newer download")

    renamer = PDFRenamer()
    assert renamer.undo_last() == 0
    assert len(renamer.undo_skipped) == 1
    assert (tmp_path / "download.pdf").read_text() == "a newer download"
    assert (tmp_path / "king_undo_target_paper.pdf").exists()


def test_dry_run_touches_nothing(tmp_path, pdf):
    pdf(tmp_path / "a.pdf", title="Dry Run Paper", author="Dee Arr")
    PDFRenamer().process_directory(tmp_path, dry_run=True)
    assert names(tmp_path) == ["a.pdf"]
    assert not pdf_renamer.RENAME_LOG_FILE.exists()


def test_recursive_finds_nested_files(tmp_path, pdf):
    (tmp_path / "sub").mkdir()
    pdf(tmp_path / "sub" / "a.pdf", title="Nested Paper Title", author="Nell Sub")
    assert PDFRenamer().process_directory(tmp_path, dry_run=True) == []
    ops = PDFRenamer().process_directory(tmp_path, recursive=True, dry_run=True)
    assert [op.new_path.name for op in ops] == ["sub_nested_paper_title.pdf"]


def test_media_renames_are_logged_and_undoable(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    Image.new("RGB", (64, 48), "red").save(tmp_path / "beach.png")
    Image.new("RGB", (64, 48), "blue").save(tmp_path / "PARK.PNG")

    ops = MediaRenamer().process_directory(tmp_path, dry_run=False)
    assert sorted(op.new_path.name for op in ops) == ["64x48.png", "64x48_1.png"]
    logged = json.loads(media_renamer.MEDIA_LOG_FILE.read_text())["operations"]
    assert len(logged) == 2
    assert all("exif" not in op["metadata"] for op in logged)

    assert MediaRenamer().undo_last() == 2
    assert names(tmp_path) == ["PARK.PNG", "beach.png"]
