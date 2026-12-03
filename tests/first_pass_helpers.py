import json
import socket
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests


def _no_network(*args, **kwargs):
    # pytest.fail escapes the library's broad except Exception handlers.
    pytest.fail("unexpected network request or unstubbed provider client")


@pytest.fixture(autouse=True)
def isolated_first_pass(tmp_path_factory, monkeypatch):
    from citewright import cli, media_renamer, pdf_renamer
    from citewright.utils import config

    home = tmp_path_factory.mktemp("home")
    config_dir = home / ".config" / "citewright"
    config_file = config_dir / "config.json"
    logs = home / ".local" / "share" / "citewright"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    monkeypatch.setenv("COLUMNS", "120")

    for name in ("CITEWRIGHT_AI_PROVIDER", "CITEWRIGHT_AI_ENABLED", "CITEWRIGHT_DRY_RUN",
                 "UNPAYWALL_EMAIL", "SEMANTIC_SCHOLAR_API_KEY", "OPENAI_API_KEY",
                 "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(requests.Session, "request", _no_network)
    monkeypatch.setattr(requests.Session, "send", _no_network)
    monkeypatch.setattr(urllib.request, "urlopen", _no_network)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", _no_network)
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _no_network)
    try:
        import httpx
    except ImportError:
        pass  # Optional SDKs and httpx need not be installed for the tests.
    else:
        monkeypatch.setattr(httpx.Client, "send", _no_network)
        monkeypatch.setattr(httpx.AsyncClient, "send", _no_network)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=_no_network))
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=_no_network))

    monkeypatch.setattr(config, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(config, "CONFIG_FILE", config_file)
    monkeypatch.setattr(config, "CACHE_DIR", home / ".cache" / "citewright")
    monkeypatch.setattr(config, "LOG_DIR", logs)
    monkeypatch.setattr(cli, "CONFIG_FILE", config_file)
    monkeypatch.setattr(pdf_renamer, "RENAME_LOG_FILE", logs / "pdf_rename_log.json")
    monkeypatch.setattr(media_renamer, "MEDIA_LOG_FILE", logs / "media_rename_log.json")
    monkeypatch.setattr(config, "_config", None)
    yield


@pytest.fixture
def without_title_matches(monkeypatch):
    """Return no remote matches when a test only needs embedded metadata."""
    from citewright.api import ArxivClient, CrossrefClient, SemanticScholarClient

    for client in (ArxivClient, CrossrefClient, SemanticScholarClient):
        monkeypatch.setattr(client, "search", lambda *args, **kwargs: [])


def run(*args):
    """Run a CLI command and surface any unexpected exception immediately."""
    from click.testing import CliRunner

    from citewright.cli import main

    return CliRunner().invoke(main, list(args), catch_exceptions=False)


def make_pdf_with_metadata(
    path: Path,
    text: str = "Body text.",
    title: str = None,
    author: str = None,
    subject: str = None,
) -> Path:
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
    if subject:
        metadata["subject"] = subject
    if metadata:
        doc.set_metadata(metadata)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def pdf_with_metadata():
    """Factory fixture for a PDF with text and optional embedded metadata."""
    return make_pdf_with_metadata


@pytest.fixture
def sample_jpeg():
    """Factory for a JPEG with distinct camera and capture dates in its EXIF."""
    from PIL import Image

    def make_jpeg(path: Path) -> Path:
        exif = Image.Exif()
        exif[0x0132] = "2025:01:02 00:00:00"  # DateTime
        exif[0x8769] = {0x9003: "2018:07:04 12:34:56"}  # DateTimeOriginal in ExifIFD
        exif[0x0110] = "Test Camera"
        with Image.new("RGB", (64, 48), "red") as image:
            image.save(path, exif=exif)
        return path

    return make_jpeg


def response_with(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        content=[SimpleNamespace(text=content)],
    )


@pytest.fixture
def model_provider(monkeypatch):
    create = Mock(return_value=response_with(json.dumps({
        "title": "Recovered Paper", "authors": ["Grace Hopper"], "year": 2020,
    })))
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        messages=SimpleNamespace(create=create),
    )
    openai = Mock(return_value=client)
    anthropic = Mock(return_value=client)
    monkeypatch.setattr(sys.modules["openai"], "OpenAI", openai)
    monkeypatch.setattr(sys.modules["anthropic"], "Anthropic", anthropic)
    return SimpleNamespace(create=create, openai=openai, anthropic=anthropic)
