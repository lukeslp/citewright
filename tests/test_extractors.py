from citewright.utils.extractors import (
    clean_text_for_filename,
    extract_identifiers,
    extract_pdf_metadata,
)


def test_doi_keeps_its_leading_10():
    for text in (
        "doi:10.1038/nature14539",
        "https://doi.org/10.1038/nature14539",
        "DOI: 10.1038/nature14539",
        "Nature 521, 436-444 (2015) doi:10.1038/nature14539.",
    ):
        assert extract_identifiers(text).doi == "10.1038/nature14539", text


def test_doi_trailing_punctuation_is_dropped():
    assert extract_identifiers("(see doi:10.1000/xyz123).").doi == "10.1000/xyz123"


def test_other_identifiers():
    ids = extract_identifiers("arXiv:1706.03762v7 [cs.CL] PMID: 26017442 ISBN 978-0-262-03384-8")
    assert ids.arxiv_id == "1706.03762v7"
    assert ids.pmid == "26017442"
    assert ids.isbn == "9780262033848"


def test_accented_names_keep_their_letters():
    assert clean_text_for_filename("Müller") == "muller"
    assert clean_text_for_filename("Erdős Pál") == "erdos_pal"
    assert clean_text_for_filename("Ångström: a study", max_words=2) == "angstrom_a"


def test_authoring_tool_titles_are_ignored(tmp_path, pdf):
    junk = pdf(tmp_path / "a.pdf", title="Microsoft Word - draft3.docx", author="Jane Smith")
    real = pdf(tmp_path / "b.pdf", title="Attention Is All You Need", author="Ashish Vaswani")
    assert extract_pdf_metadata(junk).title is None
    assert extract_pdf_metadata(junk).authors == ["Jane Smith"]
    assert extract_pdf_metadata(real).title == "Attention Is All You Need"
