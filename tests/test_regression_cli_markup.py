import pytest
from click.testing import CliRunner

from citewright.cli import main
from tests.first_pass_helpers import isolated_first_pass, run, sample_jpeg, without_title_matches


def test_pdf_target_and_filenames_are_rendered_literally(tmp_path, monkeypatch, pdf, without_title_matches):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "draft ["
    folder.mkdir()
    for target in ("draft [/red].pdf", "draft [red].pdf", "plain draft.pdf"):
        pdf(tmp_path / target, title="Ocean Study")
        result = run("pdf", target)
        assert result.exit_code == 0
        assert f"Target: {target}" in result.output
        assert target.rsplit("/", 1)[-1] in result.output
        assert "ocean_study.pdf" in result.output


def test_bibtex_paths_are_literal_in_success_and_error_messages(tmp_path, monkeypatch, pdf, without_title_matches):
    monkeypatch.chdir(tmp_path)
    pdf(tmp_path / "draft.pdf", title="Ocean Study")
    output = tmp_path / "library [red].bib"
    result = run("pdf", "draft.pdf", "--bibtex", output.name)
    assert result.exit_code == 0
    assert "BibTeX saved to: library [red].bib" in result.output
    assert output.is_file()

    invalid_output = tmp_path / "directory [red].bib"
    invalid_output.mkdir()
    result = CliRunner().invoke(main, ["pdf", "draft.pdf", "--bibtex", invalid_output.name])
    assert result.exit_code == 1
    assert "Failed to read BibTeX file directory [red].bib" in result.output


@pytest.mark.parametrize("command", ["pdf", "media"])
def test_rename_error_and_blocked_undo_render_filenames_literally(
    tmp_path, monkeypatch, pdf, sample_jpeg, without_title_matches, command
):
    from citewright import media_renamer, pdf_renamer

    if command == "pdf":
        original = pdf(tmp_path / "draft [red].pdf", title="Ocean Study")
        module = pdf_renamer
    else:
        original = sample_jpeg(tmp_path / "draft [red].jpg")
        module = media_renamer

    monkeypatch.setenv("COLUMNS", str(len(str(original)) + 120))

    def deny_rename(source, target):
        raise PermissionError(f"rename failed for {source.name}")

    with monkeypatch.context() as patch:
        patch.setattr(module, "safe_rename", deny_rename)
        result = run(command, str(original), "--execute")
    assert result.exit_code == 0
    assert f"Target: {original}" in result.output
    assert f"error: rename failed for {original.name}" in result.output

    assert run(command, str(original), "--execute").exit_code == 0
    original.write_bytes(b"keep the replacement")
    result = run("undo")
    assert result.exit_code == 0
    assert "could not restore" in result.output
    assert original.name in result.output
    assert original.read_bytes() == b"keep the replacement"


def test_config_show_renders_user_values_literally():
    result = run("config", "--unpaywall-email", "reader[red]@example.com", "--show")
    assert result.exit_code == 0
    assert "reader[red]@example.com" in result.output
