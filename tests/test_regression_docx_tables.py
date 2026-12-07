from unittest.mock import Mock

from docx import Document

from citewright.aggregator import MetadataAggregator
from citewright.api import PaperMetadata
from citewright.utils.extractors import extract_text_from_docx


def test_table_only_docx_looks_up_doi(tmp_path, monkeypatch):
    path = tmp_path / "notes.docx"
    doc = Document()
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "DOI: 10.1234/example"
    doc.save(path)
    lookup = Mock(return_value=PaperMetadata(title="Ocean Study", confidence=0.95))
    aggregator = MetadataAggregator()
    monkeypatch.setattr(aggregator.crossref, "get_by_doi", lookup)

    result = aggregator.aggregate(path)

    lookup.assert_called_once_with("10.1234/example")
    assert result.strategy == "doi_lookup"
    assert result.metadata.title == "Ocean Study"


def test_docx_collects_cells_in_order_within_the_character_limit(tmp_path):
    path = tmp_path / "rows.docx"
    doc = Document()
    doc.add_paragraph("Introduction")
    doc.save(path)
    assert extract_text_from_docx(path) == "Introduction"

    table = doc.add_table(rows=2, cols=2)
    for cell, value in zip((cell for row in table.rows for cell in row.cells), "ABCD"):
        cell.text = value
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Last"
    doc.save(path)

    assert extract_text_from_docx(path) == "Introduction\nA\nB\nC\nD\nLast"
    assert extract_text_from_docx(path, max_chars=17) == "Introduction\nA\nB"
