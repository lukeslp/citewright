import pytest

from citewright.api.clients import PaperMetadata
from citewright.bibtex_manager import BibTeXManager
from tests.bibtex_helpers import parse_generated_bibtex
from tests.first_pass_helpers import isolated_first_pass


def test_bibtex_reload_keeps_citations_after_a_title_with_a_literal_brace(tmp_path):
    bib = tmp_path / "papers.bib"
    first = PaperMetadata(title="Open { Brace", doi="10.1234/first")
    second = PaperMetadata(title="Second Paper", doi="10.1234/second")
    manager = BibTeXManager(bib)
    first_key = manager.add(first)
    second_key = manager.add(second)
    manager.save()

    assert set(parse_generated_bibtex(bib.read_text())) == {first_key, second_key}
    loaded = BibTeXManager(bib)
    assert loaded.add(second) == second_key
    assert len(loaded) == 2


@pytest.mark.parametrize("brace", ["{", "}"])
def test_existing_escaped_braces_preserve_entries_and_their_dois(tmp_path, brace):
    bib = tmp_path / "papers.bib"
    first = f"@article(first, title = {{Literal \\{brace} brace}}, doi = {{10.1234/first}})"
    second = "@article{second, title = {{Grouped} Title}, doi = {10.1234/second}}"
    bib.write_text(f"{first}\n\n{second}\n")

    loaded = BibTeXManager(bib)
    assert loaded.get("first") == first
    assert loaded.get("second") == second
    assert loaded.add(PaperMetadata(title="Other Title", doi="10.1234/first")) == "first"
    assert loaded.add(PaperMetadata(title="Other Title", doi="10.1234/second")) == "second"
    assert len(loaded) == 2


def test_doi_with_escaped_characters_is_found_after_reload(tmp_path):
    bib = tmp_path / "papers.bib"
    doi = r"10.1234/Name_(part)\{X$"
    manager = BibTeXManager(bib)
    key = manager.add(PaperMetadata(title="First Title", doi=doi))
    manager.save()

    loaded = BibTeXManager(bib)
    assert loaded.add(PaperMetadata(title="Updated Title", doi=doi.lower())) == key
    assert len(loaded) == 1


@pytest.mark.parametrize("title", [
    "{An opening ( parenthesis}",
    "{A closing ) parenthesis}",
    '"An opening ( parenthesis"',
    '"A closing ) parenthesis"',
    r'"An escaped \" quote and ) parenthesis"',
])
def test_parenthesized_entry_ignores_parentheses_in_values(tmp_path, title):
    bib = tmp_path / "papers.bib"
    first = f"@article(first, title = {title}, doi = {{10.1234/first}})"
    second = "@article(second, title = {Second Paper}, doi = {10.1234/second})"
    bib.write_text(f"{first}\n\n{second}\n")

    for _ in range(2):
        loaded = BibTeXManager(bib)
        assert loaded.get("first") == first
        assert loaded.get("second") == second
        assert loaded.add(PaperMetadata(title="Updated", doi="10.1234/first")) == "first"
        assert loaded.add(PaperMetadata(title="Updated", doi="10.1234/second")) == "second"
        assert len(loaded) == 2
        loaded.save()
