import random

import pytest

from citewright.utils.extractors import extract_identifiers
from tests.identifier_helpers import surrounding_text


def test_dois_can_end_with_balanced_parentheses():
    seed = 952041
    rng = random.Random(seed)
    failures = []
    for _ in range(300):
        doi = f"10.{rng.randrange(1000, 10000)}/part({rng.randrange(10000)})"
        text = surrounding_text(rng, "DOI: " + doi)
        found = extract_identifiers(text).doi
        if found != doi:
            failures.append((text, doi, found))

    assert len(failures) == 0, f"seed={seed}, first (input, expected, found)={failures[:1]!r}"

@pytest.mark.parametrize(
    "text,expected",
    [
        ("DOI: 10.1234/part(1)", "10.1234/part(1)"),
        ("(DOI: 10.1234/part(outer(inner))).", "10.1234/part(outer(inner))"),
        ("(DOI: 10.1234/abc).", "10.1234/abc"),
        ("10.1234/part(1);", "10.1234/part(1)"),
    ],
)
def test_doi_only_strips_external_trailing_punctuation(text, expected):
    assert extract_identifiers(text).doi == expected
