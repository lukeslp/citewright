from urllib.parse import urlsplit

import pytest

from citewright.utils import config
from tests.first_pass_helpers import isolated_first_pass, model_provider, run


@pytest.mark.parametrize(
    "provider,env_var,host",
    [
        ("openai", "OPENAI_API_KEY", "api.openai.com"),
        ("anthropic", "ANTHROPIC_API_KEY", None),
        ("gemini", "GEMINI_API_KEY", "generativelanguage.googleapis.com"),
        ("ollama", None, None),
    ],
)
def test_pdf_ai_preview_sends_filename_and_at_most_4000_characters(
    tmp_path, monkeypatch, model_provider, provider, env_var, host
):
    if env_var:
        monkeypatch.setenv(env_var, "provider-test-key")
    assert run("config", "--ai-provider", provider).exit_code == 0
    config.reload_config()

    papers = tmp_path / "papers"
    papers.mkdir()
    texts = {
        "excerpt 3999.txt": "é" * 3998 + "A",
        "excerpt 4000.txt": "é" * 3999 + "B",
        "excerpt 4001.txt": "é" * 3999 + "C" + "D",
    }
    for filename, extracted in texts.items():
        (papers / filename).write_text(extracted, encoding="utf-8")
    keys = tmp_path / "references.bib"
    result = run("pdf", str(papers), "--ai", "--bibtex", str(keys))
    assert result.exit_code == 0
    assert "hopper_2020_recovered_paper.txt" in result.output
    assert sorted(p.name for p in papers.iterdir()) == sorted(texts)
    assert "title = {Recovered Paper}" in keys.read_text()

    if provider == "anthropic":
        model_provider.anthropic.assert_called_once_with(api_key="provider-test-key")
        model_provider.openai.assert_not_called()
    elif provider == "ollama":
        model_provider.openai.assert_called_once_with(
            base_url="http://localhost:11434/v1", api_key="ollama",
        )
    else:
        model_provider.openai.assert_called_once()
        options = model_provider.openai.call_args.kwargs
        assert urlsplit(options["base_url"]).hostname == host
        assert options["api_key"] == "provider-test-key"

    assert model_provider.create.call_count == len(texts)
    for request, (filename, extracted) in zip(model_provider.create.call_args_list, texts.items()):
        if provider == "ollama":
            assert request.kwargs["model"] == "llama3.2"
        user_contents = [
            item["content"] for item in request.kwargs["messages"] if item["role"] == "user"
        ]
        assert len(user_contents) == 1
        # Split the current prompt framing to measure only the document excerpt.
        header, sent_text = user_contents[0].split("\n\nDocument text:\n", 1)
        assert header == f"Filename: {filename}"
        assert sent_text == extracted[:4000]
        assert len(sent_text) == min(len(extracted), 4000)


@pytest.mark.parametrize(
    "saved_enabled,env_enabled,flags,expected_calls",
    [
        (False, None, (), 0),
        (True, None, (), 1),
        (False, "true", (), 1),
        (True, "false", (), 0),
        (True, "false", ("--ai",), 1),
    ],
)
def test_pdf_model_config_precedence(
    tmp_path, monkeypatch, model_provider, saved_enabled, env_enabled, flags, expected_calls
):
    setting = "--ai-enabled" if saved_enabled else "--ai-disabled"
    assert run("config", "--ai-provider", "anthropic", setting).exit_code == 0
    monkeypatch.setenv("CITEWRIGHT_AI_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "environment-provider-key")
    if env_enabled is not None:
        monkeypatch.setenv("CITEWRIGHT_AI_ENABLED", env_enabled)
    config.reload_config()

    (tmp_path / "download.txt").write_text("Private notes with no searchable identifier.")
    result = run("pdf", str(tmp_path), *flags)

    assert result.exit_code == 0
    assert model_provider.create.call_count == expected_calls
    assert model_provider.openai.call_count == expected_calls
    model_provider.anthropic.assert_not_called()
    # Remove the provider override and reload to simulate the next CLI process.
    monkeypatch.delenv("CITEWRIGHT_AI_PROVIDER")
    monkeypatch.delenv("CITEWRIGHT_AI_ENABLED", raising=False)
    saved = config.reload_config()
    assert saved.ai_provider == "anthropic"
    assert saved.ai_enabled is saved_enabled
