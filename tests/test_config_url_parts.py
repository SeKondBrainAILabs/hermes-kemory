"""A Kemory URL with a query or fragment must not send requests to the wrong path."""

from pathlib import Path

import pytest

from hermes_kemory.config import ConfigError, load_config


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KEMORY_API_KEY", "kmk_test_0123456789")


# A bare "?" or "#" parses as an empty query or fragment but still swallows the appended path.
@pytest.mark.parametrize("suffix", ["?x=1", "/?x=1", "#top", "/#top", "?", "/#"])
def test_url_with_query_or_fragment_is_rejected(
    suffix: str, hermes_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEMORY_URL", "https://api.example.com" + suffix)
    with pytest.raises(ConfigError, match="query or fragment"):
        load_config(str(hermes_home))
