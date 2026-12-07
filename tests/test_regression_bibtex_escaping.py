import random

import pytest

from citewright.api.clients import PaperMetadata
from citewright.bibtex_manager import metadata_to_bibtex
from tests.bibtex_helpers import decode_latex_text, parse_generated_bibtex
from tests.first_pass_helpers import isolated_first_pass


@pytest.mark.parametrize("field", ["author", "title"])
def test_bibtex_preserves_special_literals_in_each_field(field):
    seed = 780014
    rng = random.Random(seed)
    failures = []
    alphabet = "&%$#_{}~^" if field == "author" else "\\"
    for _ in range(300):
        symbols = "".join(rng.choices(alphabet, k=rng.randrange(1, 8)))
        literal = f"Name{symbols}X{rng.randrange(1000)}"
        metadata = (
            PaperMetadata(title="Plain Title", authors=[literal]) if field == "author"
            else PaperMetadata(title=literal)
        )
        entry = metadata_to_bibtex(metadata, "paper")
        try:
            actual = decode_latex_text(parse_generated_bibtex(entry)["paper"][field])
        except ValueError as exc:
            failures.append((literal, str(exc), entry))
            continue
        if actual != literal:
            failures.append((literal, actual, entry))

    assert len(failures) == 0, f"seed={seed}, first (input, result, BibTeX)={failures[:1]!r}"


def test_all_bibtex_text_fields_escape_special_literals():
    literal = r"Name\$&%#_{}~^X"
    metadata = PaperMetadata(
        title=literal, authors=[literal], year=2020, arxiv_id=literal,
        isbn=literal, pmid=literal, venue=literal, abstract=literal,
        keywords=[literal],
    )

    fields = parse_generated_bibtex(metadata_to_bibtex(metadata, "paper"))["paper"]
    expected = dict.fromkeys(
        ("title", "author", "eprint", "isbn", "pmid", "journal", "abstract", "keywords"),
        literal,
    )
    expected.update(year="2020", archiveprefix="arXiv")
    assert {field: decode_latex_text(value) for field, value in fields.items()} == expected


def test_doi_and_url_are_written_verbatim():
    doi = "10.1000/abc_def%20(x)"
    url = "https://example.org/~user/a_b?x=1%20y&z=#frag"
    entry = metadata_to_bibtex(PaperMetadata(title="Paper", doi=doi, url=url), "paper")

    assert f"  doi = {{{doi}}},\n" in entry
    assert f"  url = {{{url}}}\n" in entry


def test_conference_booktitle_escapes_special_literals():
    venue = r"Conference $\X"
    entry = metadata_to_bibtex(PaperMetadata(title="Paper", venue=venue), "paper")

    assert decode_latex_text(parse_generated_bibtex(entry)["paper"]["booktitle"]) == venue
