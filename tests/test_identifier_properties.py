import random
import string

import pytest

from citewright.utils.extractors import extract_identifiers

from tests.first_pass_helpers import isolated_first_pass
from tests.identifier_helpers import hyphenate, isbn_cases, surrounding_text


def test_generated_dois_round_trip_through_supported_spellings():
    seed = 193530
    rng = random.Random(seed)
    for _ in range(300):
        registrant = rng.randrange(1000, 999999)
        if rng.choice((True, False)):
            registrant = f"{registrant}.{rng.randrange(100)}"
        suffix = "".join(rng.choices(string.ascii_letters + string.digits + "-_", k=12))
        doi = f"10.{registrant}/chapter.{suffix}"
        for prefix in ("", "DOI: ", "https://doi.org/", "http://dx.doi.org/"):
            text = surrounding_text(rng, prefix + doi)
            assert extract_identifiers(text).doi == doi, f"seed={seed}, input={text!r}, doi={doi!r}"


@pytest.mark.parametrize("style", ["old", "new"])
def test_generated_arxiv_ids_round_trip(style):
    seed = 170632
    rng = random.Random(seed)
    for _ in range(300):
        month = rng.randrange(1, 13)
        if style == "old":
            archive = rng.choice(("hep-th", "math", "astro-ph", "quant-ph"))
            year = rng.randrange(92, 100)
            arxiv_id = f"{archive}/{year:02}{month:02}{rng.randrange(1, 1000):03}"
            spellings = ("arXiv:", "ARXIV: ")
        else:
            year = rng.randrange(8, 25)
            width = 4 if year < 15 else 5
            arxiv_id = f"{year:02}{month:02}.{rng.randrange(1, 10**width):0{width}}"
            spellings = ("arXiv:", "https://arxiv.org/abs/", "https://arxiv.org/pdf/")
        if rng.choice((True, False)):
            arxiv_id += f"v{rng.randrange(1, 25)}"
        for prefix in spellings:
            text = surrounding_text(rng, prefix + arxiv_id)
            assert extract_identifiers(text).arxiv_id == arxiv_id, f"seed={seed}, input={text!r}"


@pytest.mark.parametrize(
    "kind,form",
    [
        pytest.param(kind, form, id=f"{form}-{kind}")
        for form in ("labelled bare", "labelled hyphenated", "bare", "hyphenated")
        for kind in ("isbn10", "isbn13-978", "isbn13-979")
        if form.startswith("labelled") or kind == "isbn13-978"
    ],
)
def test_valid_isbns_round_trip(kind, form):
    seed = 762293
    rng = random.Random(seed)
    failures = []
    for isbn in isbn_cases(rng, kind):
        spelling = hyphenate(isbn) if form.endswith("hyphenated") else isbn
        if form.startswith("labelled"):
            spelling = f"ISBN-{len(isbn)}: {spelling}"
        text = surrounding_text(rng, spelling)
        found = extract_identifiers(text).isbn
        if found != isbn:
            failures.append((text, isbn, found))

    assert len(failures) == 0, f"seed={seed}, first (input, expected, found)={failures[:1]!r}"
