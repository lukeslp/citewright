import pytest

from tests.first_pass_helpers import isolated_first_pass, run, sample_jpeg, without_title_matches


@pytest.mark.parametrize("blocked", ["old name taken", "renamed file moved", "media"])
def test_undo_reports_blocked_run_once_then_restores_older_run(
    tmp_path, pdf, sample_jpeg, without_title_matches, blocked
):
    first = pdf(tmp_path / "first.pdf", title="First Study")
    first_bytes = first.read_bytes()
    assert run("pdf", str(first), "--execute").exit_code == 0

    if blocked == "media":
        second = sample_jpeg(tmp_path / "second.jpg")
        renamed = tmp_path / "20180704_test_camera_64x48.jpg"
        command = "media"
    else:
        second = pdf(tmp_path / "second.pdf", title="Second Study")
        renamed = tmp_path / "second_study.pdf"
        command = "pdf"
    second_bytes = second.read_bytes()
    assert run(command, str(second), "--execute").exit_code == 0
    if blocked == "renamed file moved":
        moved = tmp_path / "moved.pdf"
        renamed.rename(moved)
    else:
        second.write_bytes(b"keep the replacement")

    result = run("undo")
    assert result.exit_code == 0
    assert "could not restore" in result.output
    assert not first.exists()
    assert (tmp_path / "first_study.pdf").read_bytes() == first_bytes

    result = run("undo")
    assert result.exit_code == 0
    assert "undid 1" in result.output
    assert "could not restore" not in result.output
    assert first.read_bytes() == first_bytes
    assert "No operations to undo" in run("undo").output
    if blocked == "renamed file moved":
        assert not second.exists()
        assert moved.read_bytes() == second_bytes
    else:
        assert second.read_bytes() == b"keep the replacement"
        assert renamed.read_bytes() == second_bytes
