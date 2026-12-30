import json
import time

import pytest

from hermes_kemory.redact import redact

VALUE = "abcdef123456"

KEY_WORDS = [
    "api_key",
    "api-key",
    "apikey",
    "API_KEY",
    "api_token",
    "access_token",
    "auth_token",
    "token",
    "secret",
    "client_secret",
    "password",
    "passwd",
    "pwd",
]

# K stands for the key word and V for the value. Escaped shapes are raw strings so the
# backslashes are the ones written here.
SHAPES = {
    "double-quoted": '{"K": "V"}',
    "single-quoted": "{'K': 'V'}",
    "no-space": '{"K":"V"}',
    "space-before-colon": '{"K" : "V"}',
    "assign-double": 'K="V"',
    "assign-single": "K='V'",
    "quoted-key-bare-value": '"K"=V',
    "escaped-json": r"{\"K\": \"V\"}",
    "json-inside-json": r"{\\\"K\\\": \\\"V\\\"}",
    "with-neighbour": '{"K": "V", "user": "bob"}',
}


@pytest.mark.parametrize(
    "text",
    [
        '{"api_key": "abcdef123456"}',
        '{"password": "hunter2hunter2"}',
        "{'token': 'abcdef123456'}",
        'AWS_SECRET="abcdef123456"',
    ],
)
def test_quoted_key_value_pairs_are_redacted(text: str) -> None:
    out = redact(text)
    assert "abcdef123456" not in out
    assert "hunter2hunter2" not in out


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
@pytest.mark.parametrize("key", KEY_WORDS)
def test_every_key_word_in_every_quoted_shape_is_redacted(key: str, shape: str) -> None:
    text = shape.replace("K", key).replace("V", VALUE)
    assert VALUE not in redact(text)


# Names where the key word is only part of the name: a longer "... key" name in any case, or an
# upper-case key word with a suffix.
LONGER_NAMES = [
    "secret_key",
    "secret-key",
    "secretKey",
    "SECRET_KEY",
    "aws_secret_access_key",
    "AWS_SECRET_ACCESS_KEY",
    "JWT_SECRET_SIGNING_KEY",
    "private_key",
    "privateKey",
    "PRIVATE_KEY",
    "access_key",
    "accessKey",
    "account_key",
    "AccountKey",
    "SECRET_KEY_BASE",
    "GITHUB_TOKEN_RO",
    "ACCESS_TOKEN_V2",
    "DB_PASSWORD_PROD",
    "PASSWORD2",
    "API_KEY_PROD",
    "AWS_ACCESS_KEY_ID",
]

ALL_SHAPES = SHAPES | {"env": "K=V", "yaml": "K: V", "fat-arrow": "K => V"}


@pytest.mark.parametrize("shape", ALL_SHAPES.values(), ids=ALL_SHAPES.keys())
@pytest.mark.parametrize("name", LONGER_NAMES)
def test_every_longer_name_in_every_shape_is_redacted(name: str, shape: str) -> None:
    # The value goes in first: PRIVATE_KEY holds a V, which would otherwise be replaced too.
    text = shape.replace("V", VALUE).replace("K", name)
    assert VALUE not in redact(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"api_key": "abcdef123456"}', '{"[REDACTED]"}'),
        ("{'token': 'abcdef123456'}", "{'[REDACTED]'}"),
        ('{"password":"hunter2hunter2"}', '{"[REDACTED]"}'),
        ('{"password" : "hunter2hunter2"}', '{"[REDACTED]"}'),
        ('"token"=abcdef123456', '"[REDACTED]'),
        ('AWS_SECRET="abcdef123456"', 'AWS_[REDACTED]"'),
    ],
)
def test_quoted_key_exact_outputs(text: str, expected: str) -> None:
    assert redact(text) == expected


def test_quoted_key_redaction_keeps_neighbouring_keys() -> None:
    assert redact('{"token": "abcdef123456", "user": "bob"}') == '{"[REDACTED]", "user": "bob"}'


def test_quoted_key_with_short_value_is_kept() -> None:
    text = '{"password": "short"}'
    assert redact(text) == text


def test_quoted_key_word_in_prose_is_kept() -> None:
    text = 'the "token" field is empty'
    assert redact(text) == text


@pytest.mark.parametrize(
    "text",
    [
        '{"access_token": "Bearer 8f2c1a9b7d6e5f4a3b2c1d0e"}',
        '{"token": "Bearer 8f2c1a9b7d6e5f4a3b2c1d0e"}',
        "{'auth_token': 'Bearer 8f2c1a9b7d6e5f4a3b2c1d0e'}",
        r"{\"access_token\": \"Bearer 8f2c1a9b7d6e5f4a3b2c1d0e\"}",
        "token: Bearer 8f2c1a9b7d6e5f4a3b2c1d0e",
    ],
    ids=["access_token", "token", "single-quoted", "escaped", "unquoted"],
)
def test_quoted_key_with_bearer_value_redacts_the_token(text: str) -> None:
    assert "8f2c1a9b7d6e5f4a3b2c1d0e" not in redact(text)


def test_quoted_key_with_bearer_value_exact_output() -> None:
    out = redact('{"access_token": "Bearer 8f2c1a9b7d6e5f4a3b2c1d0e"}')
    assert out == '{"[REDACTED]"}'


# '=>' assigns in PHP arrays, Ruby hashes (symbol and string keys, and Hash#inspect output with
# no spaces) and Perl's fat comma. The last line is JSON-escaped text.
FAT_ARROW_SECRETS = [
    ("$db = ['password' => 'Tr0ub4dor-and-3'];", "Tr0ub4dor-and-3"),
    ('{ :api_key => "kmy_live_9f8e7d6c5b4a3210" }', "kmy_live_9f8e7d6c5b4a3210"),
    ('{"access_token"=>"q8Zr2LmN0pX4vB7cW1"}', "q8Zr2LmN0pX4vB7cW1"),
    ("password => hunter2supersecret", "hunter2supersecret"),
    (r"{\"secret\" => \"q8Zr2LmN0pX4vB7cW1\"}", "q8Zr2LmN0pX4vB7cW1"),
]


@pytest.mark.parametrize(("text", "value"), FAT_ARROW_SECRETS)
def test_values_after_fat_arrow_keys_are_redacted(text: str, value: str) -> None:
    out = redact(text)
    assert value not in out
    assert "[REDACTED]" in out


def nested_json(text: str) -> list[str]:
    """Return text wrapped as {"m": ...}, then in 1 to 4 further levels of it."""
    levels = []
    for _ in range(5):
        text = json.dumps({"m": text})
        levels.append(text)
    return levels


@pytest.mark.parametrize(
    "text",
    [
        "password:\n  hunter22secret",
        "password\n: hunter22secret",
        "password:\r\n\thunter22secret",
        "password =>\n  hunter22secret",
        'password:\n "hunter22secret"',
    ],
    ids=["after-colon", "before-colon", "crlf-tab", "fat-arrow", "quoted-value"],
)
def test_value_after_an_escaped_line_break_is_redacted_at_every_depth(text: str) -> None:
    for nested in nested_json(text):
        out = redact(nested)
        assert "hunter22secret" not in out, nested
        assert "[REDACTED]" in out, nested


@pytest.mark.parametrize(
    "text",
    ["token =\n password = hunter22secret", "secret:\n  password: hunter22secret"],
    ids=["equals", "colon"],
)
def test_escaped_break_after_a_key_word_does_not_hide_the_next_assignment(text: str) -> None:
    for nested in nested_json(text):
        assert "hunter22secret" not in redact(nested), nested


@pytest.mark.parametrize(
    "text",
    ["reset my password\n then log in", "the token\n\n expired"],
    ids=["password", "token"],
)
def test_escaped_break_after_a_key_word_without_an_assignment_is_kept(text: str) -> None:
    for nested in nested_json(text):
        assert redact(nested) == nested


@pytest.mark.parametrize(
    "text",
    [
        ("password" + "\\n" * 255) * 200,
        "password" + "\\" * 100000,
        "password:" + "\\n" * 50000,
        ("password:" + "\\n " * 128 + '"') * 250,
    ],
    ids=["breaks-after-key-words", "backslashes", "breaks-after-colon", "full-break-runs"],
)
def test_long_escaped_break_runs_stay_fast(text: str) -> None:
    start = time.monotonic()
    redact(text)
    assert time.monotonic() - start < 5
