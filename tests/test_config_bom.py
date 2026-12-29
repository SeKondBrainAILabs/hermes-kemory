"""kemory.json saved with a UTF-8 byte order mark (as Windows Notepad does) is still read."""

from pathlib import Path

import pytest

from hermes_kemory.config import CONFIG_FILENAME, load_config


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KEMORY_API_KEY", "kmk_test_0123456789")


def test_config_file_with_utf8_bom_is_read(hermes_home: Path) -> None:
    (hermes_home / CONFIG_FILENAME).write_text(
        '{"auto_capture": false, "gateways": true}', encoding="utf-8-sig"
    )
    config = load_config(str(hermes_home))
    assert config.auto_capture is False
    assert config.gateways is True
