from unittest.mock import Mock
from urllib.parse import quote

import requests

from citewright import aggregator as ag
from citewright.api import PaperMetadata
from citewright.utils import config
from tests.first_pass_helpers import isolated_first_pass, run


def test_doi_requests_use_only_the_identifier_and_configured_credentials(tmp_path, monkeypatch):
    assert run("config", "--unpaywall-email", "saved@example.com").exit_code == 0
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "scholar-test-key")
    monkeypatch.setenv("UNPAYWALL_EMAIL", "environment@example.com")
    config.reload_config()

    doi = "10.1234/metadata.2020"
    path = tmp_path / "private-filename.txt"
    path.write_text(f"Confidential laboratory notes. See doi:{doi}.")
    calls = []

    def request(session, method, url, **kwargs):
        calls.append((method, url, kwargs["params"], session.headers.get("x-api-key")))
        if "unpaywall.org" in url:
            return Mock(json=lambda: {
                "title": "Recovered Reference", "year": 2020, "doi": doi,
                "z_authors": [{"given": "Jane", "family": "Smith"}],
            })
        return Mock(json=lambda: {})

    monkeypatch.setattr(requests.Session, "request", request)
    result = run("pdf", str(tmp_path))

    assert result.exit_code == 0
    assert "smith_2020_recovered_reference.txt" in result.output
    encoded_doi = quote(doi, safe="")
    crossref, scholar, unpaywall = calls
    assert crossref == ("GET", f"https://api.crossref.org/works/{encoded_doi}", None, None)
    method, url, params, key = scholar
    assert (method, url, key) == (
        "GET", f"https://api.semanticscholar.org/graph/v1/paper/{doi}", "scholar-test-key",
    )
    assert set(params) == {"fields"}
    assert unpaywall == (
        "GET", f"https://api.unpaywall.org/v2/{encoded_doi}", {"email": "environment@example.com"},
        None,
    )
    assert "private-filename" not in repr(calls)
    assert "Confidential laboratory notes" not in repr(calls)


def test_embedded_title_is_the_only_search_input_and_model_runs_after_misses(
    tmp_path, pdf, monkeypatch
):
    from citewright.ai_analyzer import AIAnalyzer

    title = "A Study of Coral Reefs"
    body = "Body text that must stay out of search requests."
    doi = "10.1234/coral"
    path = pdf(tmp_path / "private draft.pdf", text=f"{body} DOI: {doi}", title=title)
    metadata = Mock(wraps=ag.extract_pdf_metadata)
    monkeypatch.setattr(ag, "extract_pdf_metadata", metadata)
    calls = []

    def request(session, method, url, **kwargs):
        metadata.assert_called_once_with(path)
        assert method == "GET"
        assert kwargs.get("data") is None and kwargs.get("json") is None
        assert body not in repr((url, kwargs))
        assert path.name not in repr((url, kwargs))
        params = kwargs["params"]
        if "/works/" in url or "/paper/10." in url or "unpaywall.org" in url:
            calls.append("identifier")
            return Mock(json=lambda: {})
        if "semanticscholar.org" in url:
            assert params["query"] == title
            calls.append("scholar title")
        elif "arxiv.org" in url:
            assert params["search_query"] == f'all:"{title}" OR abs:"{title}" OR ti:"{title}"'
            calls.append("arxiv title")
            return Mock(text='<feed xmlns="http://www.w3.org/2005/Atom"/>')
        else:
            assert url == "https://api.crossref.org/works"
            assert params["query"] == title
            calls.append("crossref title")
        return Mock(json=lambda: {})

    def model(text, *, filename):
        calls.append("model")
        return PaperMetadata(title="Model Answer", authors=["Sam Smith"], year=2019)

    analyze = Mock(side_effect=model)
    monkeypatch.setattr(requests.Session, "request", request)
    monkeypatch.setattr(AIAnalyzer, "analyze_text", analyze)
    title_searches = ["arxiv title", "crossref title", "scholar title"]

    result = run("pdf", str(tmp_path))
    assert result.exit_code == 0
    assert calls[:3] == ["identifier"] * 3
    assert sorted(calls[3:]) == title_searches
    analyze.assert_not_called()

    metadata.reset_mock()
    calls.clear()
    result = run("pdf", str(tmp_path), "--ai", "--execute")
    assert result.exit_code == 0
    assert calls[:3] == ["identifier"] * 3
    assert sorted(calls[3:-1]) == title_searches
    assert calls[-1:] == ["model"]
    analyze.assert_called_once_with(f"{body} DOI: {doi}", filename=path.name)
    assert (tmp_path / "smith_2019_model_answer.pdf").exists()
    assert not path.exists()
