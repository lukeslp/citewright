from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest
import requests

from citewright.api.clients import SemanticScholarClient

session_request = requests.Session.request


@pytest.mark.parametrize(
    "doi,encoded",
    [
        ("10.1234/reef#appendix", "10.1234/reef%23appendix"),
        ("10.1234/reef?part=2", "10.1234/reef%3Fpart%3D2"),
        ("10.1234/reef/a%20b", "10.1234/reef/a%2520b"),
    ],
)
def test_semantic_scholar_sends_complete_doi_in_prepared_path(monkeypatch, doi, encoded):
    client = SemanticScholarClient()
    monkeypatch.setattr(client.session, "request", session_request.__get__(client.session))
    # The session's request path prepares the URL before the stubbed transport sees it.
    send = Mock(return_value=Mock(json=lambda: {"title": "Ocean Study"}))
    monkeypatch.setattr(client.session, "send", send)

    for identifier, expected in (("10.1234/reef", "10.1234/reef"), (doi, encoded)):
        assert client.get_by_doi(identifier).title == "Ocean Study"
        request = send.call_args.args[0]
        assert urlsplit(request.path_url).path == f"/graph/v1/paper/{expected}"
        assert not urlsplit(request.url).fragment
