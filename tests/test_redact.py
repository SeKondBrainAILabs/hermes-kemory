import json
import time

import pytest

from hermes_kemory.redact import redact

# Each sample is a full credential in the shape one alternative of the pattern matches.
CREDENTIALS = [
    "Bearer abcdef12345678",
    "bearer   abc.def-ghi_jkl",
    "api_key=abcdef123456",
    "api-key: abcdef123456",
    "apikey = abcdef123456",
    "api_token=abcdef123456",
    "access_token: abcdef123456",
    "auth_token=abcdef123456",
    "token=abcdef123456",
    "secret: abcdef123456",
    "password=hunter2hunter2",
    "passwd: hunter2hunter2",
    "pwd=hunter2hunter2",
    'password: "quoted-secret-value',
    "sk-" + "a1B2c3D4e5F6g7H8i9J0",
    "ghp_" + "A" * 20,
    "gho_" + "b" * 20,
    "ghu_" + "C" * 20,
    "ghs_" + "d" * 20,
    "ghr_" + "E" * 20,
    "AKIA" + "ABCDEFGHIJKLMNOP",
    "AKIA" + "0123456789ABCDEF",
    "xoxb-" + "1234567890",
    "xoxa-" + "1234567890",
    "xoxp-" + "abcdefghij-klm",
    "xoxr-" + "1234567890",
    "xoxs-" + "1234567890",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkw.SflKxwRJSMeKKF2QT4fwpMeJf36P",
    "-----BEGIN RSA PRIVATE KEY-----",
    "-----BEGIN PRIVATE KEY-----",
    "-----BEGIN OPENSSH PRIVATE KEY-----",
]


@pytest.mark.parametrize("credential", CREDENTIALS)
def test_redacts_each_credential_shape(credential: str) -> None:
    assert redact(f"before {credential} after") == "before [REDACTED] after"


def test_redaction_is_case_insensitive() -> None:
    assert redact("BEARER ABCDEF12345678") == "[REDACTED]"
    assert redact("API_KEY=ABCDEF123456") == "[REDACTED]"
    assert redact("akia" + "abcdefghijklmnop") == "[REDACTED]"


def test_short_values_are_not_credentials() -> None:
    assert redact("password=short") == "password=short"
    assert redact("Bearer short") == "Bearer short"
    assert redact("sk-tooshort") == "sk-tooshort"


@pytest.mark.parametrize(
    "prose",
    [
        "the token expired yesterday",
        "please reset my password",
        "What does the secret ingredient do?",
        "Explain bearer of bad news",
        "",
        # The Token scheme in ordinary sentences, with placeholders, and a value
        # one character short of the minimum.
        "Authorization: token expired",
        "Authorization: Token expired: sign in again",
        "Authorization: token missing/invalid",
        "Authorization: Token Authentication is off",
        "Authorization: Token $API_TOKEN1",
        "Authorization: Token <token1>",
        'headers={"Authorization": f"Token {token1}"}',
        "Authorization: Token {token1}",
        "Authorization: Token YOUR_TOKEN_HERE",
        "Authorization: token\nabcdef123456 is the build",
        "Authorization: Token abc12",
    ],
)
def test_keeps_ordinary_prose(prose: str) -> None:
    assert redact(prose) == prose


# The 40-hex shape of Django REST Framework and classic GitHub tokens. Built by concatenation so no
# complete token literal sits here.
HEX_TOKEN = "9944b09199c6" + "2bcf9418ad84" + "6dd0e4bbdfc6ee4b"


@pytest.mark.parametrize(
    "line",
    [
        "Authorization: Token " + HEX_TOKEN,
        "-H 'Authorization: token " + HEX_TOKEN + "'",
        '{"Authorization": "Token ' + HEX_TOKEN + '"}',
        # JSON-escaped: a literal backslash before each quote.
        '{\\"Authorization\\": \\"Token ' + HEX_TOKEN + '\\"}',
        'conn.setRequestProperty("Authorization", "Token ' + HEX_TOKEN + '")',
        "Proxy-Authorization: Token " + HEX_TOKEN,
        'proxy_set_header Authorization "Token ' + HEX_TOKEN + '";',
        "{'Authorization' => 'Token " + HEX_TOKEN + "'}",
        "headers['Authorization'] = 'Token " + HEX_TOKEN + "'",
        "HTTP_AUTHORIZATION=Token " + HEX_TOKEN,
        "AUTHORIZATION: TOKEN " + HEX_TOKEN,
        'authorization := "Token ' + HEX_TOKEN + '"',
    ],
)
def test_authorization_token_is_redacted_in_every_header_form(line: str) -> None:
    assert redact(line) == line.replace(HEX_TOKEN, "[REDACTED]")


@pytest.mark.parametrize("extra_levels", range(5))
@pytest.mark.parametrize(
    "payload",
    [
        {"Authorization": "Token " + HEX_TOKEN},
        {"m": "GET /\r\nAuthorization: Token " + HEX_TOKEN},
    ],
    ids=["header_key", "header_line"],
)
def test_authorization_token_is_redacted_in_nested_json(
    payload: dict[str, str], extra_levels: int
) -> None:
    text = json.dumps(payload)
    for _ in range(extra_levels):
        text = json.dumps({"msg": text})
    assert redact(text) == text.replace(HEX_TOKEN, "[REDACTED]")


@pytest.mark.parametrize(
    "value",
    [
        "YnhveTpR" + "VkhzSXZvZUxz",  # mixed case, no digit
        "admin:" + "hunterhunter",
        "abcdefghijklmnop" + "==",
        "abc" + "123",  # the shortest value that goes
    ],
)
def test_authorization_token_value_shapes_are_redacted(value: str) -> None:
    assert redact("Authorization: Token " + value) == "Authorization: Token [REDACTED]"


def test_long_authorization_token_is_redacted_whole() -> None:
    token = "A1b2C3" * 100 + "tail9"
    assert redact("Authorization: Token " + token) == "Authorization: Token [REDACTED]"


def test_secret_after_an_authorization_token_is_redacted() -> None:
    line = "Authorization: Token " + HEX_TOKEN + " password=" + "hunter2hunter2"
    assert redact(line) == "Authorization: Token [REDACTED] [REDACTED]"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # A keyword assignment as the value.
        ("Authorization: Token token=" + "ab:cdefghijkl", "Authorization: Token [REDACTED]"),
        # An sk- key inside a longer value.
        (
            "Authorization: Token x-sk-" + "a1B2c3D4e5F6g7H8i9J0/tail end",
            "Authorization: Token [REDACTED] end",
        ),
        # A match that starts inside the value and runs past its end.
        (
            "Authorization: Token x1token=" + "abc\\defghij end",
            "Authorization: Token [REDACTED] end",
        ),
    ],
)
def test_overlapping_matches_become_one_placeholder(line: str, expected: str) -> None:
    assert redact(line) == expected


@pytest.mark.parametrize(
    "text",
    [
        ("authorization: token" + " " * 40) * 1900,
        ("Authorization: Token " + "A" * 255 + "a" * 256 + " ") * 220,
        ("Authorization: Token " + "a" * 510 + ": ") * 220,
        "Authorization: Token " + "a" * 115000,
    ],
    ids=["separators", "mixed_case_words", "no_match_words", "one_long_word"],
)
def test_authorization_token_pattern_stays_fast(text: str) -> None:
    start = time.monotonic()
    redact(text)
    assert time.monotonic() - start < 5


SECRET = "abcdef123456"


@pytest.mark.parametrize(
    "text",
    [
        f"AWS_SECRET_ACCESS_KEY={SECRET}",
        f"secret_key={SECRET}",
        f'{{"secret_key": "{SECRET}"}}',
    ],
)
def test_credential_key_with_suffix_is_redacted(text: str) -> None:
    assert SECRET not in redact(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"AWS_SECRET_ACCESS_KEY={SECRET}", "AWS_[REDACTED]"),
        (f"secret_key={SECRET}", "[REDACTED]"),
        (f'{{"secret_key": "{SECRET}"}}', '{"[REDACTED]"}'),
    ],
)
def test_longer_name_and_its_value_become_one_placeholder(text: str, expected: str) -> None:
    assert redact(text) == expected


def test_pasted_env_file_keeps_everything_but_the_secrets() -> None:
    env = (
        "AWS_REGION=eu-central-1\n"
        f"AWS_SECRET_ACCESS_KEY={SECRET}\n"
        "DB_PASSWORD_PROD=12345678\n"
        "TOKEN_COUNT=123456\n"
        "DEBUG=true"
    )
    assert redact(env) == (
        "AWS_REGION=eu-central-1\nAWS_[REDACTED]\nDB_[REDACTED]\nTOKEN_COUNT=123456\nDEBUG=true"
    )


@pytest.mark.parametrize("text", ['{outer}: "{inner}: {value}"', "{outer}:\n{inner}: {value}"])
@pytest.mark.parametrize(
    ("outer", "inner"),
    [
        ("password", "secret_key"),
        ("password", "DB_PASSWORD_PROD"),
        ("secret_key", "DB_PASSWORD_PROD"),
        ("DB_PASSWORD_PROD", "secret_key"),
    ],
)
def test_longer_name_inside_another_patterns_value_is_redacted(
    outer: str, inner: str, text: str
) -> None:
    assert SECRET not in redact(text.format(outer=outer, inner=inner, value=SECRET))


@pytest.mark.parametrize(
    "text",
    [
        "TOKEN_COUNT=123456",
        'TOKEN_LIMIT: "123456"',
        "MAX_TOKENS=4096000",
        "token_count: 123456",
        "primary_key: customer_id",
        "public_key=abcdef123456",
        "secret_key=short",
        "the secret key is stored in vault",
    ],
)
def test_keeps_counts_other_keys_and_prose(text: str) -> None:
    assert redact(text) == text


@pytest.mark.parametrize("inner", ["password", "token", "api_key", "secret"])
@pytest.mark.parametrize(
    "outer", ["secret_key", "access_key", "SECRET_KEY_BASE", "DB_PASSWORD_PROD"]
)
def test_secret_inside_a_longer_names_value_is_redacted(outer: str, inner: str) -> None:
    assert SECRET not in redact(f'{outer}: "{inner}: {SECRET}"')


def test_adjacent_secrets_are_replaced_one_by_one() -> None:
    keys = "AKIA" + "ABCDEFGHIJKLMNOP" + "AKIA" + "0123456789ABCDEF"
    assert redact(keys) == "[REDACTED][REDACTED]"
