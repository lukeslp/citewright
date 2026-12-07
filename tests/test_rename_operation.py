"""RenameOperation: the unit behind every preview, rename and undo."""

from citewright.pdf_renamer import RenameOperation


def operation(tmp_path, dry_run, content=b"original bytes"):
    source = tmp_path / "source.pdf"
    source.write_bytes(content)
    return RenameOperation(source, tmp_path / "target.pdf", None, "test", dry_run=dry_run)


def test_a_dry_run_reports_success_but_changes_nothing(tmp_path):
    op = operation(tmp_path, dry_run=True)
    assert op.execute() is True
    assert op.executed is False
    assert [p.name for p in tmp_path.iterdir()] == ["source.pdf"]


def test_undoing_a_dry_run_does_nothing(tmp_path):
    op = operation(tmp_path, dry_run=True)
    op.execute()
    # A dry run never renamed anything, so there is nothing to undo even when the
    # old name is free and an unrelated file sits at the target.
    (tmp_path / "source.pdf").unlink()
    (tmp_path / "target.pdf").write_bytes(b"someone else's file")
    assert op.undo() is False
    assert not (tmp_path / "source.pdf").exists()
    assert (tmp_path / "target.pdf").read_bytes() == b"someone else's file"


def test_undoing_an_operation_that_never_ran_does_nothing(tmp_path):
    op = operation(tmp_path, dry_run=False)
    (tmp_path / "source.pdf").unlink()
    (tmp_path / "target.pdf").write_bytes(b"someone else's file")
    assert op.undo() is False
    assert not (tmp_path / "source.pdf").exists()
    assert (tmp_path / "target.pdf").read_bytes() == b"someone else's file"


def test_a_real_rename_keeps_the_bytes_and_undo_restores_the_name(tmp_path):
    op = operation(tmp_path, dry_run=False)
    assert op.execute() is True and op.executed is True
    assert not (tmp_path / "source.pdf").exists()
    assert (tmp_path / "target.pdf").read_bytes() == b"original bytes"
    assert op.undo() is True and op.executed is False
    assert (tmp_path / "source.pdf").read_bytes() == b"original bytes"
    assert not (tmp_path / "target.pdf").exists()


def test_a_real_rename_never_replaces_an_existing_file(tmp_path):
    op = operation(tmp_path, dry_run=False)
    (tmp_path / "target.pdf").write_bytes(b"already here")
    assert op.execute() is False
    assert op.executed is False and op.error
    assert (tmp_path / "target.pdf").read_bytes() == b"already here"
    assert (tmp_path / "source.pdf").read_bytes() == b"original bytes"


def test_undo_does_not_run_when_the_renamed_file_is_gone(tmp_path):
    op = operation(tmp_path, dry_run=False)
    assert op.execute() is True
    (tmp_path / "target.pdf").unlink()
    assert op.undo() is False
    assert not (tmp_path / "source.pdf").exists()
