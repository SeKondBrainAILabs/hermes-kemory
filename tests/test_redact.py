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
        "multi-task-learning-pipeline-tuning",
        "check the disk-space-monitoring-dashboard",
        "github_pat_expiry_warning_threshold",
        "sk-proj-short",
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


MODERN_KEYS = [
    "sk-" + "proj-" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4z",
    "sk-" + "ant-" + "api03-" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4z_AbCdEf-GhIjKl",
    "github_" + "pat_" + "11ABCDEFG0" + "a" * 12 + "_" + "B" * 59,
]
MODERN_KEY_IDS = ["openai-project", "anthropic", "github-fine-grained-pat"]


@pytest.mark.parametrize("key", MODERN_KEYS, ids=MODERN_KEY_IDS)
def test_redacts_modern_key_shapes(key: str) -> None:
    assert redact(f"before {key} after") == "before [REDACTED] after"


@pytest.mark.parametrize(
    "key",
    [
        "sk-" + "svcacct-" + "Zz9_" * 10,
        "sk-" + "A1b2" * 5 + "-tail_" + "B" * 8,
        "sk-" + "proj-" + "Q7x" * 5 + "sk-" + "A" * 16 + "_" + "TAIL" * 3,
    ],
    ids=["other-prefix", "dash-after-long-run", "long-run-in-the-middle"],
)
def test_redacts_whole_sk_key_with_dashes_anywhere(key: str) -> None:
    assert redact(f"before {key} after") == "before [REDACTED] after"


@pytest.mark.parametrize("key", MODERN_KEYS, ids=MODERN_KEY_IDS)
@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        (r"\n", ""),
        ("q=key%3D", "&x=1"),
        (r"\u003c", ">"),
        ("是", ""),
        ("(", ")."),
        ('"', '",'),
    ],
    ids=["escaped-newline", "percent-encoded", "unicode-escape", "cjk", "parentheses", "quotes"],
)
def test_redacts_modern_keys_next_to_escapes_and_punctuation(
    prefix: str, suffix: str, key: str
) -> None:
    assert redact(prefix + key + suffix) == prefix + "[REDACTED]" + suffix


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("sk-prod-db-password: hunter2hunter2", "hunter2hunter2"),
        ("export SK-STAGING-API_TOKEN=abcdef123456", "abcdef123456"),
        (
            "sk-"
            + "build-cache-key-"
            + "eyJhbGciOiJIUzI1NiJ9."
            + "eyJzdWIiOiIxMjM0In0."
            + "SIG" * 4,
            "SIG" * 4,
        ),
        (MODERN_KEYS[2] + "password=hunter2hunter2", "hunter2hunter2"),
    ],
    ids=["password-label", "token-label", "jwt", "password-after-github-pat"],
)
def test_key_shaped_name_does_not_hide_the_secret_after_it(text: str, secret: str) -> None:
    assert secret not in redact(text)
