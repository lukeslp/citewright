import pytest

from citewright.utils import config
from tests.first_pass_helpers import isolated_first_pass, model_provider, run


@pytest.mark.parametrize("enable_with", ["saved config", "environment"])
def test_pdf_header_matches_effective_model_setting(
    tmp_path, monkeypatch, model_provider, enable_with
):
    notes = tmp_path / "notes.txt"
    notes.write_text("Private notes with no searchable identifier.")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    saved = "--ai-enabled" if enable_with == "saved config" else "--ai-disabled"
    assert run("config", "--ai-provider", "openai", saved).exit_code == 0
    if enable_with == "environment":
        monkeypatch.setenv("CITEWRIGHT_AI_ENABLED", "true")
    config.reload_config()

    result = run("pdf", str(notes))
    assert result.exit_code == 0
    model_provider.create.assert_called_once()
    assert "LLM: Enabled" in result.output

    model_provider.create.reset_mock()
    monkeypatch.setenv("CITEWRIGHT_AI_ENABLED", "false")
    config.reload_config()
    result = run("pdf", str(notes))
    assert result.exit_code == 0
    model_provider.create.assert_not_called()
    assert "LLM: Disabled" in result.output

    result = run("pdf", str(notes), "--ai")
    assert result.exit_code == 0
    model_provider.create.assert_called_once()
    assert "LLM: Enabled" in result.output
