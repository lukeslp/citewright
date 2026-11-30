"""
Shared test setup.

Every test runs with a throwaway HOME (config and rename logs land there),
no network access, and LLM analysis switched off unless a test turns it on.
"""

import os
import tempfile

# Must happen before citewright is imported: its paths are built from HOME.
os.environ["HOME"] = tempfile.mkdtemp(prefix="citewright-test-home-")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import requests  # noqa: E402


def _no_network(*args, **kwargs):
    raise requests.ConnectionError("network access is disabled in tests")


@pytest.fixture(autouse=True)
def isolated(tmp_path_factory, monkeypatch):
    from citewright import media_renamer, pdf_renamer
    from citewright.utils import config

    logs = tmp_path_factory.mktemp("logs")

    for name in ("CITEWRIGHT_AI_PROVIDER", "CITEWRIGHT_AI_ENABLED", "CITEWRIGHT_DRY_RUN",
                 "UNPAYWALL_EMAIL", "SEMANTIC_SCHOLAR_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(requests.Session, "request", _no_network)
    monkeypatch.setattr(pdf_renamer, "RENAME_LOG_FILE", logs / "pdf_rename_log.json")
    monkeypatch.setattr(media_renamer, "MEDIA_LOG_FILE", logs / "media_rename_log.json")
    monkeypatch.setattr(config, "_config", None)
    yield


def make_pdf(path: Path, text: str = "Body text.", title: str = None, author: str = None) -> Path:
    """Write a one-page PDF with the given text and embedded metadata."""
    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=10)
    metadata = {}
    if title:
        metadata["title"] = title
    if author:
        metadata["author"] = author
    if metadata:
        doc.set_metadata(metadata)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def pdf():
    """Factory fixture: pdf(path, text=..., title=..., author=...)."""
    return make_pdf
