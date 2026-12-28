import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docx import Document

from citewright import __version__
from citewright.api import CrossrefClient, PaperMetadata
from citewright.media_renamer import MediaRenamer
from citewright.utils import config
from tests.first_pass_helpers import isolated_first_pass, run, sample_jpeg as jpeg, without_title_matches

pytestmark = pytest.mark.usefixtures("without_title_matches")


def names(directory):
    return sorted(p.name for p in directory.iterdir())


def test_pdf_is_a_dry_run_by_default(tmp_path, pdf):
    pdf(tmp_path / "a.pdf", title="Command Line Paper", author="Cee Ell")
    result = run("pdf", str(tmp_path))
    assert result.exit_code == 0
    assert "dry run" in result.output.lower()
    assert "a.pdf" in result.output
    assert "ell_command_line_paper.pdf" in result.output
    assert names(tmp_path) == ["a.pdf"]



def test_explicit_dry_run_wins_over_execute(tmp_path, pdf):
    pdf(tmp_path / "a.pdf", title="Command Line Paper", author="Cee Ell")
    result = run("pdf", str(tmp_path), "--dry-run", "--execute")
    assert result.exit_code == 0
    assert "ell_command_line_paper.pdf" in result.output
    assert names(tmp_path) == ["a.pdf"]



def test_recursive_pdf_command_processes_all_supported_documents(tmp_path, pdf, monkeypatch):
    root = tmp_path / "papers"
    # A folder named like a processed paper is still traversed. The README
    # does not specify hidden-file handling. find_files documents extension matching.
    nested = root / "smith_2020_folder.pdf"
    nested.mkdir(parents=True)
    inputs = {
        "pdf": pdf(nested / "download.PDF", text="doi:10.1234/example-pdf"),
        "txt": nested / ".hidden.txt",
        "md": nested / "notes.md",
        "docx": nested / "download.docx",
        "py": nested / "script.py",
    }
    inputs["txt"].write_text("doi:10.1234/example-txt")
    inputs["md"].write_text("# Reference\n\ndoi:10.1234/example-md")
    inputs["py"].write_text("# doi:10.1234/example-py\n")
    doc = Document()
    doc.add_paragraph("doi:10.1234/example-docx")
    doc.save(inputs["docx"])
    ignored = nested / "other.csv"
    ignored.write_text("doi:10.1234/should-not-be-read")
    input_bytes = {ext: path.read_bytes() for ext, path in inputs.items()}
    lookups = []

    def lookup(self, doi):
        lookups.append(doi)
        kind = doi.rsplit("-", 1)[-1]
        return PaperMetadata(
            title=f"Example {kind}", authors=["Ada Lovelace"], year=2020, confidence=0.95
        )

    monkeypatch.setattr(CrossrefClient, "get_by_doi", lookup)
    assert run("pdf", str(root), "--execute").exit_code == 0
    assert lookups == []
    assert all(path.exists() for path in inputs.values())

    bib = tmp_path / "library.bib"
    result = run("pdf", str(root), "-r", "--execute", "--bibtex", str(bib))
    assert result.exit_code == 0
    assert sorted(lookups) == sorted(f"10.1234/example-{ext}" for ext in inputs)
    assert names(nested) == sorted(
        ["other.csv"] + [f"lovelace_2020_example_{ext}.{ext}" for ext in inputs]
    )
    for ext, original in input_bytes.items():
        assert (nested / f"lovelace_2020_example_{ext}.{ext}").read_bytes() == original
        assert f"title = {{Example {ext}}}" in bib.read_text()
    assert ignored.read_text() == "doi:10.1234/should-not-be-read"


def test_dry_run_creates_and_updates_bibtex(tmp_path, pdf):
    papers = tmp_path / "papers"
    papers.mkdir()
    output = tmp_path / "library.bib"
    pdf(papers / "a.pdf", title="First Reference", author="Ada Lovelace")
    result = run("pdf", str(papers), "--bibtex", str(output))
    assert result.exit_code == 0
    assert "lovelace_first_reference.pdf" in result.output
    assert names(papers) == ["a.pdf"]
    assert "title = {First Reference}" in output.read_text()

    pdf(papers / "b.pdf", title="Second Reference", author="Grace Hopper")
    result = run("pdf", str(papers), "--bibtex", str(output), "--execute", "--dry-run")
    assert result.exit_code == 0
    assert "hopper_second_reference.pdf" in result.output
    assert names(papers) == ["a.pdf", "b.pdf"]
    saved = output.read_text()
    assert saved.count("title = {First Reference}") == 1
    assert saved.count("title = {Second Reference}") == 1


def test_config_cli_saves_and_displays_configuration():
    defaults = run("config", "--show")
    assert defaults.exit_code == 0
    assert "ollama" in defaults.output and "False" in defaults.output

    assert run("config", "--ai-provider", "openai").exit_code == 0
    config.reload_config()
    assert run("config", "--ai-enabled").exit_code == 0
    config.reload_config()
    assert run("config", "--unpaywall-email", "reader@example.com").exit_code == 0
    config.reload_config()
    assert run("config", "--max-title-words", "3").exit_code == 0
    saved = config.reload_config()
    assert saved.ai_provider == "openai"
    assert saved.ai_enabled is True
    assert saved.max_title_words == 3
    assert saved.unpaywall_email == "reader@example.com"

    shown = run("config", "--show")
    assert shown.exit_code == 0
    assert "openai" in shown.output and "True" in shown.output
    assert "reader@example.com" in shown.output
    cfg = run("config", "--ai-disabled")
    assert cfg.exit_code == 0
    assert config.reload_config().ai_enabled is False


@pytest.mark.parametrize("configured", [None, "OpenAI", "Anthropic", "Google Gemini"])
def test_sources_reports_cloud_key_presence_and_ollama_unchecked(monkeypatch, configured):
    key_names = {"OpenAI": "OPENAI_API_KEY", "Anthropic": "ANTHROPIC_API_KEY",
                 "Google Gemini": "GEMINI_API_KEY"}
    if configured:
        monkeypatch.setenv(key_names[configured], "fake-key")
    result = run("sources")
    assert result.exit_code == 0
    for service in ("Crossref", "Semantic Scholar", "arXiv", "PubMed", "OpenLibrary", "Unpaywall"):
        assert service in result.output
    lines = result.output.splitlines()
    assert any("Ollama" in line and "Unchecked" in line for line in lines)
    for provider, env_var in key_names.items():
        status = "Configured" if provider == configured else "Not configured"
        assert any(provider in line and env_var in line and status in line for line in lines)
    assert "fake-key" not in result.output


def test_media_uses_exif_capture_date_and_obeys_preview_flags(tmp_path, jpeg):
    original = jpeg(tmp_path / "IMG_0001.JPG")
    contents = original.read_bytes()
    expected = "20180704_test_camera_64x48.jpg"
    for flags in ((), ("--execute", "--dry-run")):
        result = run("media", str(tmp_path), *flags)
        assert result.exit_code == 0
        assert expected in result.output
        assert names(tmp_path) == [original.name]

    result = run("media", str(tmp_path), "--execute")
    assert result.exit_code == 0
    assert names(tmp_path) == [expected]
    assert (tmp_path / expected).read_bytes() == contents


def test_media_recursion_includes_videos(tmp_path, monkeypatch):
    nested = tmp_path / "nested"
    nested.mkdir()
    original = nested / "Camera Clip.MP4"
    contents = b"video fixture bytes for the stubbed decoder"
    original.write_bytes(contents)
    capture = Mock()
    capture.isOpened.return_value = True
    capture.get.side_effect = {"width": 128, "height": 72, "fps": 24, "frames": 48}.__getitem__
    decoder = Mock(return_value=capture)
    # OpenCV is an optional extra. Substitute its decoder at the call boundary.
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(
        VideoCapture=decoder,
        CAP_PROP_FRAME_WIDTH="width",
        CAP_PROP_FRAME_HEIGHT="height",
        CAP_PROP_FPS="fps",
        CAP_PROP_FRAME_COUNT="frames",
    ))

    assert run("media", str(tmp_path), "--execute").exit_code == 0
    decoder.assert_not_called()
    result = run("media", str(tmp_path), "-r", "--execute")

    assert result.exit_code == 0
    decoder.assert_called_once_with(str(original))
    capture.release.assert_called_once()
    assert names(nested) == ["128x72.mp4"]
    assert (nested / "128x72.mp4").read_bytes() == contents


@pytest.mark.parametrize("suffix", [".TXT", ".pdf", ""])
@pytest.mark.parametrize("flags", [(), ("--execute",)])
def test_media_rejects_unsupported_single_file(tmp_path, monkeypatch, suffix, flags):
    original = tmp_path / f"Keep This Name{suffix}"
    original.write_bytes(b"unchanged contents")
    generate = Mock(side_effect=AssertionError("filename generation must not run"))
    monkeypatch.setattr(MediaRenamer, "generate_filename", generate)

    result = run("media", str(original), *flags)

    assert result.exit_code == 0
    assert "unsupported" in result.output.lower()
    generate.assert_not_called()
    assert names(tmp_path) == [original.name]
    assert original.read_bytes() == b"unchanged contents"
