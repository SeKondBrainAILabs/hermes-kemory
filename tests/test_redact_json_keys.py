import json
import time
from collections.abc import Callable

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
QUOTED_SHAPES = {name: shape for name, shape in SHAPES.items() if name != "quoted-key-bare-value"}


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


@pytest.mark.parametrize(
    "text",
    [
        '{"password": "correct horse battery"}',
        "{'password': 'correct horse battery'}",
    ],
)
def test_quoted_value_with_spaces_is_fully_redacted(text: str) -> None:
    out = redact(text)
    for word in ("correct", "horse", "battery"):
        assert word not in out, out


@pytest.mark.parametrize(
    "value",
    ["correct horse battery", "ab correct horse battery", "correct, horse; battery}"],
    ids=["spaces", "short-first-word", "punctuation"],
)
@pytest.mark.parametrize("shape", QUOTED_SHAPES.values(), ids=QUOTED_SHAPES.keys())
@pytest.mark.parametrize("key", KEY_WORDS)
def test_no_word_of_a_quoted_value_survives(key: str, shape: str, value: str) -> None:
    out = redact(shape.replace("K", key).replace("V", value))
    for word in value.split():
        assert word not in out, out


@pytest.mark.parametrize(
    "encode",
    [json.dumps, repr, lambda data: json.dumps(json.dumps(data))],
    ids=["json", "repr", "json-inside-json"],
)
@pytest.mark.parametrize(
    "value",
    [
        'say "correct horse" battery',
        "it's a correct horse battery",
        "correct horse battery\\",
        "correct horse \\ battery",
    ],
    ids=["double-quotes", "apostrophe", "ends-in-backslash", "backslash-inside"],
)
def test_quotes_and_backslashes_inside_a_quoted_value_do_not_end_it(
    value: str, encode: Callable[[dict[str, str]], str]
) -> None:
    out = redact(encode({"password": value, "user": "bob the builder"}))
    for word in ("correct", "horse", "battery"):
        assert word not in out, out
    assert "bob the builder" in out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"password": "correct horse battery"}', '{"[REDACTED]"}'),
        ("{'password': 'correct horse battery'}", "{'[REDACTED]'}"),
        (
            '{"password": "correct horse battery", "user": "bob the builder"}',
            '{"[REDACTED]", "user": "bob the builder"}',
        ),
        ('{"password": "to be or not"}', '{"[REDACTED]"}'),
        ('{"password": "ab cde"}', '{"[REDACTED]"}'),
        ('token: "abc def ghi" and pwd="jkl mno pqr"', '[REDACTED]" and [REDACTED]"'),
    ],
)
def test_quoted_value_with_spaces_exact_outputs(text: str, expected: str) -> None:
    assert redact(text) == expected


def test_quoted_value_is_replaced_whole_up_to_4096_characters() -> None:
    longest = ("ab " * 1366)[:4095] + "z"
    assert redact('{"password": "' + longest + '"}') == '{"[REDACTED]"}'
    too_long = '{"password": "' + ("ab " * 1366)[:4096] + 'z"}'
    assert redact(too_long) == too_long


def test_quoted_value_after_an_escaped_line_break_is_replaced_whole() -> None:
    # Levels 1 to 4 only: a quote at level 5 has 31 backslashes, more than the pattern takes.
    for nested in nested_json('password:\n "correct horse battery"')[:4]:
        out = redact(nested)
        for word in ("correct", "horse", "battery"):
            assert word not in out, out


def test_secret_after_a_quoted_prompt_label_is_redacted() -> None:
    out = redact('read -p "Password: " pw; export SECRET="correct horse battery"')
    for word in ("correct", "horse", "battery"):
        assert word not in out, out


@pytest.mark.parametrize(
    "text",
    [
        '{"password": "", "note": "plain text here"}',
        '{"password": "ab cd", "user": "bob the builder"}',
        '{"tokens": "three small words", "password_hint": "my first pet"}',
        'the "token" field is "always empty here"',
    ],
    ids=["empty", "five-characters", "other-keys", "prose"],
)
def test_quoted_text_that_is_not_a_secret_value_is_kept(text: str) -> None:
    assert redact(text) == text
