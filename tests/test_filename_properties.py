import re

from citewright.api import PaperMetadata
from citewright.pdf_renamer import PDFRenamer
from tests.first_pass_helpers import isolated_first_pass

from tests.filename_helpers import metadata_cases


def test_generated_names_have_safe_components_and_are_deterministic():
    seed = 391024
    renamer = PDFRenamer()
    for original, author, year, title in metadata_cases(seed):
        case = f"seed={seed}, input={(str(original), author, year, title)!r}"
        metadata = PaperMetadata(title=title, authors=[author] if author else [], year=year)
        name = renamer.generate_filename(metadata, original)
        # Windows device names get one trailing underscore ("lpt1_"); nothing else may.
        stem = r"(?:(?:con|prn|aux|nul|com[1-9]|lpt[1-9])_|[a-z0-9]+(?:_[a-z0-9]+)*)"
        pattern = stem + re.escape(original.suffix.lower())
        assert re.fullmatch(pattern, name), f"{case}, output={name!r}"
        assert renamer.generate_filename(metadata, original) == name, case
