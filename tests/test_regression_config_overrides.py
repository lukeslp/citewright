import json

from citewright.utils import config
from tests.first_pass_helpers import isolated_first_pass, model_provider, run


def test_email_change_does_not_persist_temporary_cloud_enablement(
    tmp_path, monkeypatch, model_provider
):
    assert run("config", "--ai-provider", "ollama", "--ai-disabled").exit_code == 0
    notes = tmp_path / "notes.txt"
    notes.write_text("Private notes with no searchable identifier.")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with monkeypatch.context() as overrides:
        overrides.setenv("CITEWRIGHT_AI_PROVIDER", "openai")
        overrides.setenv("CITEWRIGHT_AI_ENABLED", "true")
        config.reload_config()
        assert run("config", "--unpaywall-email", "you@example.com").exit_code == 0

    saved = config.reload_config()
    assert run("pdf", str(notes)).exit_code == 0
    model_provider.openai.assert_not_called()
    model_provider.create.assert_not_called()
    assert saved.ai_provider == "ollama"
    assert saved.ai_enabled is False
    assert saved.unpaywall_email == "you@example.com"


def test_config_updates_only_explicit_fields_and_preserves_saved_fields(monkeypatch):
    path = config.CONFIG_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"dry_run": True, "log_level": "DEBUG"}))
    monkeypatch.setenv("CITEWRIGHT_DRY_RUN", "false")
    monkeypatch.setenv("UNPAYWALL_EMAIL", "temporary@example.com")
    monkeypatch.setenv("CITEWRIGHT_AI_PROVIDER", "openai")
    config.reload_config()

    assert run("config", "--ai-provider", "ollama", "--ai-enabled").exit_code == 0
    assert json.loads(path.read_text()) == {
        "dry_run": True, "log_level": "DEBUG", "ai_provider": "ollama", "ai_enabled": True,
    }
    assert run("config", "--max-title-words", "3").exit_code == 0
    assert config.reload_config().max_title_words == 3
