from click.testing import CliRunner

from citewright import __version__
from citewright.cli import main


def run(*args):
    return CliRunner().invoke(main, list(args), catch_exceptions=False)


def names(directory):
    return sorted(p.name for p in directory.iterdir())


def test_help_and_version():
    result = run("--help")
    assert result.exit_code == 0
    for command in ("pdf", "media", "undo", "config", "sources"):
        assert command in result.output
    assert __version__ in run("--version").output


def test_pdf_is_a_dry_run_by_default(tmp_path, pdf):
    pdf(tmp_path / "a.pdf", title="Command Line Paper", author="Cee Ell")
    result = run("pdf", str(tmp_path))
    assert result.exit_code == 0
    assert "dry run" in result.output.lower()
    assert names(tmp_path) == ["a.pdf"]


def test_explicit_dry_run_wins_over_execute(tmp_path, pdf):
    pdf(tmp_path / "a.pdf", title="Command Line Paper", author="Cee Ell")
    assert run("pdf", str(tmp_path), "-n", "--execute").exit_code == 0
    assert names(tmp_path) == ["a.pdf"]


def test_execute_then_undo(tmp_path, pdf):
    pdf(tmp_path / "a.pdf", title="Command Line Paper", author="Cee Ell")
    assert run("pdf", str(tmp_path), "--execute").exit_code == 0
    assert names(tmp_path) == ["ell_command_line_paper.pdf"]

    result = run("undo")
    assert "undid 1" in result.output
    assert names(tmp_path) == ["a.pdf"]
    assert "No operations to undo" in run("undo").output
