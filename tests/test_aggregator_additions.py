from unittest import mock

import pytest

from citewright import aggregator as ag
from citewright.aggregator import MetadataAggregator
from citewright.ai_analyzer import AIAnalyzer
from citewright.utils.config import get_config
from tests.first_pass_helpers import isolated_first_pass, pdf_with_metadata as pdf, run, sample_jpeg as jpeg
from tests.test_aggregator import _hit


def test_embedded_author_provides_a_fallback_without_remote_metadata(tmp_path, pdf, monkeypatch):
    path = pdf(
        tmp_path / "draft.pdf", text="Plain prose.", author="Ada Lovelace",
        subject="Publication year: 2016",
    )
    analyze = mock.Mock()
    monkeypatch.setattr(AIAnalyzer, "analyze_text", analyze)

    result = MetadataAggregator().aggregate(path)

    assert result.local_metadata.authors == ["Ada Lovelace"]
    assert result.strategy == "local_metadata"
    assert result.metadata.authors == ["Ada Lovelace"]
    assert result.metadata.year == 2016
    analyze.assert_not_called()


@pytest.mark.parametrize(
    "text,client,method,expected_id,strategy",
    [
        ("arXiv:hep-th/9901001v2", ag.ArxivClient, "get_by_id", "hep-th/9901001v2", "arxiv_lookup"),
        ("ISBN 978-0-262-03384-8", ag.OpenLibraryClient, "get_by_isbn", "9780262033848",
         "isbn_lookup"),
        ("PMID: 26017442", ag.PubMedClient, "get_by_pmid", "26017442", "pmid_lookup"),
    ],
)
def test_identifier_hits_precede_embedded_title_search_and_model(
    tmp_path, pdf, monkeypatch, text, client, method, expected_id, strategy
):
    path = pdf(tmp_path / "draft.pdf", text=text, title="Embedded Title For Search")
    found = _hit("Authoritative Reference")
    lookup = mock.Mock(return_value=found)
    analyze = mock.Mock()
    monkeypatch.setattr(client, method, lookup)
    monkeypatch.setattr(AIAnalyzer, "analyze_text", analyze)
    get_config().ai_enabled = True

    result = MetadataAggregator().aggregate(path)

    lookup.assert_called_once_with(expected_id)
    analyze.assert_not_called()
    assert result.strategy == strategy
    assert result.metadata is found


def test_image_only_pdf_is_skipped_even_with_ai(tmp_path, jpeg, monkeypatch):
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf

    image = jpeg(tmp_path / "scan-image.jpg")
    path = tmp_path / "scanned.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_image(page.rect, filename=str(image))
        document.save(str(path))
    original_contents = path.read_bytes()
    analyze = mock.Mock()
    monkeypatch.setattr(AIAnalyzer, "analyze_text", analyze)

    result = run("pdf", str(tmp_path), "--ai", "--execute")

    assert result.exit_code == 0
    assert "scanned.pdf" in result.output
    assert "unchanged" in result.output
    assert path.read_bytes() == original_contents
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scan-image.jpg", "scanned.pdf"]
    analyze.assert_not_called()
