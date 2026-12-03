import pytest

from citewright.utils.extractors import _open_pdf, extract_pdf_metadata
from tests.first_pass_helpers import isolated_first_pass, run, without_title_matches


def set_metadata(path, **metadata):
    with _open_pdf(path) as doc:
        doc.set_metadata({**doc.metadata, **metadata})
        doc.saveIncr()


def test_standard_pdf_creation_date_supplies_year_in_preview(tmp_path, pdf, without_title_matches):
    path = pdf(tmp_path / "download.pdf", title="Ocean Study", author="Ada Lovelace")
    set_metadata(path, creationDate="D:20200101120000Z", modDate="2019", subject="Report from 2018")

    result = run("pdf", str(path))

    assert result.exit_code == 0
    assert "lovelace_2020_ocean_study.pdf" in result.output
    assert path.is_file()


@pytest.mark.parametrize("date", ["20200203141516", "D:20200203141516+05'30'", "20200203141516-0400"])
def test_pdf_modification_date_accepts_pdf_date_variants(tmp_path, pdf, date):
    path = pdf(tmp_path / "download.pdf")
    set_metadata(path, creationDate="unknown", modDate=date, subject="Report from 2018")
    assert extract_pdf_metadata(path).year == 2020

    set_metadata(path, creationDate="May 2019", modDate=date, subject="Report from 2018")
    assert extract_pdf_metadata(path).year == 2019
