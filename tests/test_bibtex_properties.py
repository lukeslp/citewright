import random

import pytest

from citewright.api.clients import PaperMetadata
from citewright.bibtex_manager import BibTeXManager, metadata_to_bibtex

from tests.bibtex_helpers import decode_latex_text, parse_generated_bibtex
from tests.first_pass_helpers import isolated_first_pass


def test_random_bibtex_text_fields_escape_special_characters():
    seed = 490251
    rng = random.Random(seed)
    for _ in range(300):
        plain = "Study " + "".join(rng.choices("abcXYZé山🙂&%$#_{}~^ ", k=rng.randrange(1, 70)))
        metadata = PaperMetadata(title=plain, venue=plain, abstract=plain, keywords=[plain])
        entry = metadata_to_bibtex(metadata, "paper")
        expected = dict.fromkeys(("title", "journal", "abstract", "keywords"), plain)
        try:
            parsed = parse_generated_bibtex(entry)
            actual = {field: decode_latex_text(value) for field, value in parsed["paper"].items()}
        except ValueError as exc:
            pytest.fail(f"seed={seed}, input={expected!r}, BibTeX={entry!r}, error={exc}")
        assert actual == expected, f"seed={seed}, input={expected!r}, BibTeX={entry!r}"


def test_bibtex_update_preserves_the_existing_entry_and_preamble_verbatim(tmp_path):
    bib = tmp_path / "papers.bib"
    preamble = '@preamble{"\\newcommand{\\fieldnotes}{Field Notes}"}'
    manual_entry = """@article(manual2020,
    title         = {Notes on {Natural History}},
    author        = "Ng, Alice",
    year          = 2020,
    journal       = "Field Notes" # " Series"
)"""
    bib.write_text(f"{preamble}\n\n{manual_entry}\n")
    manager = BibTeXManager(bib)
    manager.add(PaperMetadata(title="New Field Notes", year=2021))
    manager.save()

    text = bib.read_text()
    assert text.count(preamble) == 1
    assert text.count(manual_entry) == 1
    assert "title = {New Field Notes}" in text
