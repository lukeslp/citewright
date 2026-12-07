import pytest

from citewright.utils import config
from tests.first_pass_helpers import isolated_first_pass, run, without_title_matches


@pytest.mark.parametrize("limit", ["-1", "0", "-2"])
def test_config_rejects_title_word_limit_below_one(tmp_path, pdf, without_title_matches, limit):
    path = pdf(tmp_path / "draft.pdf", title="One Two Three")
    assert run("config", "--max-title-words", "2").exit_code == 0
    assert "one_two.pdf" in run("pdf", str(path)).output
    before = config.CONFIG_FILE.read_bytes()

    result = run("config", "--max-title-words", limit)

    assert result.exit_code == 2
    assert "Invalid value for '--max-title-words'" in result.output
    assert config.CONFIG_FILE.read_bytes() == before
    assert run("config", "--max-title-words", "1").exit_code == 0
    assert "one.pdf" in run("pdf", str(path)).output
