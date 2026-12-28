import random

import pytest

from citewright.api.clients import PaperMetadata
from citewright.bibtex_manager import BibTeXManager
from tests.bibtex_helpers import parse_generated_bibtex
from tests.first_pass_helpers import isolated_first_pass


@pytest.mark.parametrize("identified", [False, True], ids=["no-identifiers", "with-dois"])
def test_random_citations_with_colliding_base_keys_stay_unique_and_stable(tmp_path, identified):
    seed = 341090
    rng = random.Random(seed)
    citations = [
        PaperMetadata(
            title=f"Study {index} on {rng.choice(('Tundra', 'Marshes', 'Reefs'))}",
            authors=["Ada Lovelace"],
            year=2020,
            doi=f"10.1234/study-{index}" if identified else None,
        )
        for index in range(300)
    ]
    bib = tmp_path / "papers.bib"
    first = BibTeXManager(bib)
    original_keys = [first.add(metadata) for metadata in citations]
    first.save()

    original_entries = parse_generated_bibtex(bib.read_text())
    assert len(original_entries) == len(citations), f"seed={seed}, input={citations!r}"
    for key, metadata in zip(original_keys, citations):
        assert original_entries[key]["title"] == metadata.title, f"seed={seed}, input={metadata!r}"

    rerun = BibTeXManager(bib)
    mismatches = []
    for metadata, key in zip(citations, original_keys):
        actual = rerun.add(metadata)
        if actual != key:
            mismatches.append((metadata, key, actual))
    rerun.save()

    assert len(mismatches) == 0, (
        f"seed={seed}, first (input, expected key, new key)={mismatches[:1]!r}, "
        f"entries before={len(original_entries)}, entries after={len(rerun)}"
    )
    assert parse_generated_bibtex(bib.read_text()) == original_entries, (
        f"seed={seed}, input titles={[item.title for item in citations]!r}"
    )


def test_reloading_after_removing_the_base_key_keeps_the_suffixed_key(tmp_path):
    bib = tmp_path / "papers.bib"
    manager = BibTeXManager(bib)
    first_key = manager.add(PaperMetadata(title="Study One"))
    second = PaperMetadata(title=r"Study Two \$")
    second_key = manager.add(second)
    assert manager.remove(first_key)
    manager.save()

    loaded = BibTeXManager(bib)
    assert loaded.add(second) == second_key
    assert len(loaded) == 1


def test_citation_without_ascii_letters_keeps_its_key_after_reload(tmp_path):
    bib = tmp_path / "papers.bib"
    citation = PaperMetadata(title="海洋", authors=["山田"])
    manager = BibTeXManager(bib)
    key = manager.add(citation)
    manager.save()

    assert key
    loaded = BibTeXManager(bib)
    assert loaded.add(citation) == key
    assert len(loaded) == 1


@pytest.mark.parametrize("field,value", [("doi", "10.1234/coral_reef"), ("arxiv_id", "math/9901001v2")])
def test_duplicate_identifiers_work_in_existing_bibtex(tmp_path, field, value):
    bib = tmp_path / "papers.bib"
    bib_field = "eprint" if field == "arxiv_id" else field
    bib.write_text(f'@article{{existing, title = "Old Title", {bib_field} = "{value}"}}\n')

    manager = BibTeXManager(bib)
    assert manager.add(PaperMetadata(title="New Title", **{field: value})) == "existing"
    assert len(manager) == 1


@pytest.mark.parametrize("title", [
    "{A title containing doi = {10.1234/nested}}",
    '"A title containing doi = {10.1234/nested}"',
    'prefix # "A title containing doi = {10.1234/nested}"',
])
def test_identifier_text_inside_title_is_not_a_duplicate(tmp_path, title):
    bib = tmp_path / "papers.bib"
    entry = f'@article{{existing, title = {title}, DOI = "10.1234/real"}}'
    bib.write_text(entry)

    manager = BibTeXManager(bib)
    assert manager.add(PaperMetadata(title="Real Paper", doi="10.1234/real")) == "existing"
    added = manager.add(PaperMetadata(title="Another Paper", doi="10.1234/nested"))
    assert added != "existing"
    assert len(manager) == 2
    assert manager.get("existing") == entry
