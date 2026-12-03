import random
from unittest.mock import Mock

import pytest

from citewright.aggregator import MetadataAggregator
from citewright.api import OpenLibraryClient
from citewright.utils.extractors import extract_identifiers
from tests.first_pass_helpers import isolated_first_pass
from tests.identifier_helpers import hyphenate, isbn_cases, surrounding_text


@pytest.mark.parametrize("kind", ["isbn10", "isbn13-978"])
def test_isbns_with_invalid_checksums_are_rejected(kind):
    seed = 950172
    rng = random.Random(seed)
    failures = []
    for valid in isbn_cases(rng, kind):
        invalid = valid[:-1] + ("0" if valid[-1] != "0" else "1")
        for spelling in (invalid, hyphenate(invalid)):
            for prefix in (f"ISBN-{len(invalid)}: ", ""):
                text = surrounding_text(rng, prefix + spelling)
                found = extract_identifiers(text).isbn
                if found is not None:
                    failures.append((text, found))

    assert len(failures) == 0, f"seed={seed}, first (input, found)={failures[:1]!r}"

@pytest.mark.parametrize(
    "isbn,hyphenated",
    [
        ("080442957X", "0-804-42957-X"),
        ("0131103628", "0-13-110362-8"),
        ("9780262033848", "978-0-262-03384-8"),
        ("9780131103627", "978-0-13-110362-7"),
        ("9791090636071", "979-1-090-63607-1"),
    ],
)
def test_labelled_isbns_round_trip_with_or_without_hyphens(isbn, hyphenated):
    for label in ("ISBN", f"ISBN-{len(isbn)}"):
        for spelling in (isbn, hyphenated, hyphenated.lower()):
            assert extract_identifiers(f"{label}: {spelling}").isbn == isbn

def test_an_invalid_isbn_does_not_hide_a_later_valid_one():
    text = "ISBN: 0-804-42957-0. ISBN: 0-804-42957-X."
    assert extract_identifiers(text).isbn == "080442957X"

def test_an_invalid_isbn13_is_not_truncated_to_a_valid_isbn10():
    assert extract_identifiers("ISBN: 0 306 40615 2 000").isbn is None

@pytest.mark.parametrize("isbn", ["ISBN-10: 0804429570", "ISBN-13: 9780262033840", "ISBN: 9791090636070"])
def test_invalid_isbns_are_not_looked_up(tmp_path, monkeypatch, isbn):
    path = tmp_path / "reference.txt"
    path.write_text(f"Reference: {isbn}.")
    lookup = Mock()
    monkeypatch.setattr(OpenLibraryClient, "get_by_isbn", lookup)

    result = MetadataAggregator().aggregate(path)

    assert result.identifiers.isbn is None
    lookup.assert_not_called()
