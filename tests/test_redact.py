import base64
import json
import time

import pytest

from hermes_kemory.redact import redact

from .test_redact_json_keys import nested_json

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


VALUE = "examplevalue1234"


@pytest.mark.parametrize(
    "declaration",
    [
        f'password := "{VALUE}"',
        f'token := "{VALUE}"',
        f'secret := []byte("{VALUE}")',
    ],
)
def test_redacts_go_short_declarations(declaration: str) -> None:
    redacted = redact(f"before {declaration} after")
    assert VALUE not in redacted
    assert "[REDACTED]" in redacted


def test_redacts_value_nested_in_go_short_declaration() -> None:
    redacted = redact(f'token := &oauth2.Token{{AccessToken: "{VALUE}"}}')
    assert VALUE not in redacted
    assert "[REDACTED]" in redacted


@pytest.mark.parametrize(
    ("declaration", "expected"),
    [
        (f'token:="{VALUE}"', '[REDACTED]"'),
        (f'dbPassword := "{VALUE}"', 'db[REDACTED]"'),
        (f"token := `{VALUE}`", "[REDACTED]"),
        (f'secret := [32]byte([]byte("{VALUE}"))', '[REDACTED]"))'),
        (f'secret := []rune("{VALUE}")', '[REDACTED]")'),
        (f'secret := string("{VALUE}")', '[REDACTED]")'),
        (f'secret := []byte(\n\t"{VALUE}")', '[REDACTED]")'),
        # Six characters is the shortest value that goes.
        ('password := "abc123"', '[REDACTED]"'),
        ('password := "abc12"', 'password := "abc12"'),
        # The name declared on the next line is not the value of the line above.
        (f'token :=\npassword := "{VALUE}"', 'token :=\n[REDACTED]"'),
    ],
)
def test_go_short_declaration_shapes(declaration: str, expected: str) -> None:
    assert redact(declaration) == expected


@pytest.mark.parametrize(
    "code",
    [
        f'password := "{VALUE}"',
        f'secret := []byte(\n\t"{VALUE}")',
        f'token :=\n\tdbPassword := "{VALUE}"',
    ],
    ids=["plain", "conversion_over_two_lines", "name_on_next_line"],
)
def test_go_short_declarations_are_redacted_in_nested_json(code: str) -> None:
    for text in nested_json(code):
        redacted = redact(text)
        assert VALUE not in redacted
        assert "[REDACTED]" in redacted


@pytest.mark.parametrize(
    "text",
    [
        "token := nil",
        'token := ""',
        "count := 123456",
        "use `token :=`, then `x` here",
        "Go declares the token with := and a value",
    ],
)
def test_go_short_declarations_without_a_secret_are_kept(text: str) -> None:
    assert redact(text) == text


@pytest.mark.parametrize(
    "text",
    [
        ("token :=" + " " * 40) * 2300,
        "token := " + "[]byte(" * 15000,
        ("token := []byte(" + "\\" * 31) * 2300,
        ("token :=" + "\\n" * 250) * 230,
        "token:=" * 16000,
    ],
    ids=["spaces", "conversions", "backslashes", "escaped_breaks", "repeated_names"],
)
def test_go_short_declaration_pattern_stays_fast(text: str) -> None:
    start = time.monotonic()
    redact(text)
    assert time.monotonic() - start < 5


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


# The -u/--user cases below are the ones Kemory's Claude Code plugin tests its pattern with.


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("-u admin:", ""),
        ("--user admin:", ""),
        ("--user=admin:", ""),
        ("-uadmin:", ""),
        ("-u$USER:", ""),
        ("-u${USER}:", ""),
        ("-u:", ""),
        ("-sSu admin:", ""),
        ("-U proxy:", ""),
        ("--proxy-user proxy:", ""),
        ('-u "admin:', '"'),
        ("--user='admin:", "'"),
        ('-u "$USER":', ""),
        ('-u "admin":', ""),
        ("-u 'admin':", ""),
        ("-u $USER:", ""),
        ("-u :", ""),
    ],
)
def test_user_flag_passwords_are_redacted(before: str, after: str) -> None:
    # Exact output: only the password goes.
    line = f"curl {before}S3cretPassw0rd{after} https://x.test"

    assert redact(line) == f"curl {before}[REDACTED]{after} https://x.test"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            'curl -u "admin:my pass S3cretPassw0rd" https://x.test',
            'curl -u "admin:[REDACTED]" https://x.test',
        ),
        (
            'curl -u admin:"my S3cretPassw0rd" https://x.test',
            "curl -u admin:[REDACTED] https://x.test",
        ),
        (
            'curl -u "admin":"S3cretPassw0rd" https://x.test',
            'curl -u "admin":[REDACTED] https://x.test',
        ),
        (
            "curl -u 'admin':'S3cretPassw0rd' https://x.test",
            "curl -u 'admin':[REDACTED] https://x.test",
        ),
        ("$CURL -u admin:S3cretPassw0rd x.test", "$CURL -u admin:[REDACTED] x.test"),
        (
            '["curl", "-u", "admin:S3cretPassw0rd", "https://x.test"]',
            '["curl", "-u", "admin:[REDACTED]", "https://x.test"]',
        ),
        (
            "curl -u admin:a:b@c,d;S3cretPassw0rd https://x.test",
            "curl -u admin:[REDACTED] https://x.test",
        ),
        (
            "curl -u 'admin:$ecretS3cretPassw0rd' https://x.test",
            "curl -u 'admin:[REDACTED]' https://x.test",
        ),
        (
            "curl -u admin:S3cretPassw0rd password=hunter22x",
            "curl -u admin:[REDACTED] [REDACTED]",
        ),
    ],
)
def test_quoted_and_escaped_user_flag_passwords_are_redacted(line: str, expected: str) -> None:
    assert redact(line) == expected


# Glued quotes and JSON-escaped text, where the backslashes are literal.
@pytest.mark.parametrize(
    "line",
    [
        'curl -u"admin:S3cretPassw0rd" x',
        r"curl -u \"admin\":\"S3cretPassw0rd\" x",
        "curl -u'$USER:S3cretPassw0rd' x",
        r"-u \"admin:S3cretPassw0rd z\"",
        r'{"cmd": "curl -u \"$USER\":S3cretPassw0rd x"}',
        r"a\ncurl -u admin:S3cretPassw0rd x",
        r'{"cmd": "curl -u admin:\"my S3cretPassw0rd\" x"}',
        r'curl -u admin:"my\"x S3cretPassw0rd" x',
    ],
)
def test_quoted_and_escaped_user_flag_passwords_leave_nothing_behind(line: str) -> None:
    redacted = redact(line)

    assert "S3cretPassw0rd" not in redacted
    assert "[REDACTED]" in redacted


def test_every_covered_user_flag_shape_is_redacted() -> None:
    # Every flag with every user name and quoting, plain and JSON-encoded.
    flags = ("-u ", "-u", "-U ", "-sSu ", "--user ", "--user=", "--proxy-user ")
    users = ("admin", "a.b+c@corp.test", "$USER", "${USER}", "CORP\\admin", "")
    commands = []
    for flag in flags:
        for user in users:
            values = [f"{user}:S3cretPassw0rd"]
            for q in ("'", '"'):
                values += [
                    f"{q}{user}{q}:S3cretPassw0rd",
                    f"{user}:{q}my S3cretPassw0rd{q}",
                    f"{q}{user}{q}:{q}my S3cretPassw0rd{q}",
                    f"{q}{user}:my S3cretPassw0rd{q}",
                ]
            for value in values:
                # Not covered: an empty quoted user name glued to the flag.
                if flag == "-u" and not user and value[0] in "'\"":
                    continue
                commands.append(f"curl {flag}{value} x")
    lines = []
    for command in commands:
        lines += [command, json.dumps({"cmd": command})]
    for q in ("'", '"'):
        for flag in ("-u", "-U", "--user", "--proxy-user"):
            argv = f"[{q}curl{q}, {q}{flag}{q}, {q}admin:my S3cretPassw0rd{q}]"
            lines += [argv, json.dumps(argv)]
    assert len(lines) == 760

    wrong = []
    for line in lines:
        redacted = redact(line)
        if "S3cretPassw0rd" in redacted or redacted.count("[REDACTED]") != 1:
            wrong.append((line, redacted))
    assert wrong == []


def test_user_flag_passwords_in_nested_json_are_redacted() -> None:
    # Each further JSON level adds backslashes before the argument's own quotes: 31 of them at
    # the fourth.
    argv = ["curl", "-u", "admin:S3cretPassw0rd"]
    lines = (
        'curl -u "admin:S3cretPassw0rd" x',
        'curl -u "admin":"S3cretPassw0rd" x',
        'curl -u"admin:S3cretPassw0rd" x',
        'curl --user="admin:my pass S3cretPassw0rd" x',
        'curl -u admin:"my S3cretPassw0rd" x',
        json.dumps(argv),
        json.dumps(argv, indent=2),
    )
    for line in lines:
        text = json.dumps({"m": line})
        for depth in range(5):
            redacted = redact("log: " + text)
            assert "S3cretPassw0rd" not in redacted, (line, depth)
            assert "[REDACTED]" in redacted, (line, depth)
            text = json.dumps({"msg": text})


@pytest.mark.parametrize(
    "line",
    [
        'curl -u "$USER:$PASS" x',
        'curl -u "$USER":"$PASS" x',
        'docker run --user "1000:1000" img',
        'curl -u "admin" https://x.test:8443',
    ],
)
def test_user_flag_references_in_nested_json_are_kept(line: str) -> None:
    text = json.dumps({"m": line})
    for _ in range(5):
        assert redact("log: " + text) == "log: " + text
        text = json.dumps({"msg": text})


# No password: a bare or empty user, a uid:gid pair, a URL, a variable or placeholder, and text
# that only names the flag.
@pytest.mark.parametrize(
    "line",
    [
        "curl -u admin https://ci.example.test:8443/api",
        "curl -u admin: https://x.test",
        "curl -u: x",
        "sudo -u postgres psql",
        "git push -u origin HEAD:main",
        "systemctl --user status: ok",
        "curl -u '' https://x.test:8443/a",
        'curl -u "admin":"" https://x.test',
        "docker run -u 1000:1000 img",
        "docker run -u1000:1000 img",
        'docker run --user "1000:1000" img',
        'docker run --user "$(id -u):$(id -g)" img',
        'docker run -u "$(id -u)":"$(id -g)" img',
        "docker run -u $(id -u):$(id -g) img",
        "docker run -u$(id -u):$(id -g) img",
        "curl -u $USER:$PASS https://x.test",
        "curl -u$USER:$PASS x",
        'curl -u "${USER}:${PASS}" https://x.test',
        'curl -u "$USER":"$PASS" https://x.test',
        'curl -u "$USER:$PASS" https://x.test',
        "curl -u <user>:<password> https://x.test",
        'sqlmap -u "http://site.test/?id=1"',
        "ffuf -u https://site.test:8443/FUZZ",
        "pip install --user git+https://github.com/x/y",
        'the "-u" option: it sets the user',
        "'-u' means: unbuffered output",
        "-u: the user name",
        "use -u/--user: name and password",
        '{"--user": "admin", "x": "y"}',
        '["curl","-u","admin","https://x.test:8443"]',
        'p.add_argument("--user")  # note: required',
        'p.add_argument("-u", "--user", help="login: name")',
    ],
)
def test_user_flag_without_a_password_is_kept(line: str) -> None:
    assert redact(line) == line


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


BASIC = "dXNlcjpwYXNzd29yZDEyMw=="


def test_url_userinfo_password_is_redacted() -> None:
    out = redact("postgres://admin:S3cretPassw0rd@db.internal:5432/app")
    assert "S3cretPassw0rd" not in out


def test_basic_auth_credential_is_redacted() -> None:
    out = redact("Authorization: Basic dXNlcjpwYXNzd29yZDEyMw==")
    assert "dXNlcjpwYXNzd29yZDEyMw==" not in out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("postgres://admin:pw1@db:5432/app", "postgres://admin:[REDACTED]@db:5432/app"),
        ("redis://:hunter2@cache:6379/0", "redis://:[REDACTED]@cache:6379/0"),
        ("postgres://app:p@ss@db/app", "postgres://app:[REDACTED]@db/app"),
        ("postgres://me@srv:hunter2@db/app", "postgres://me@srv:[REDACTED]@db/app"),
        ("http://o'brien:hunter2@h", "http://o'brien:[REDACTED]@h"),
        (r"https:\/\/u:hunter2@host\/x", r"https:\/\/u:[REDACTED]@host\/x"),
        ("http://a:1/b ftp://u:hunter2@h", "http://a:1/b ftp://u:[REDACTED]@h"),
        ("mysql://u:12345@h/db", "mysql://u:[REDACTED]@h/db"),
        (
            '{"db":"postgres://u:hunter2@h","owner":"jo@x.com"}',
            '{"db":"postgres://u:[REDACTED]@h","owner":"jo@x.com"}',
        ),
        (
            '["http://localhost:8080","amqp://u:p@ss@h","jo@x.com"]',
            '["http://localhost:8080","amqp://u:[REDACTED]@h","jo@x.com"]',
        ),
    ],
)
def test_url_password_exact_outputs(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize("scheme", ["postgres", "postgresql+asyncpg", "mongodb+srv", "HTTPS"])
@pytest.mark.parametrize(
    "password",
    ["S3cretPassw0rd", "p;w,'x\"y}z", "a:b@c", "%2Fx%40y", "80)xyzzy", "x" * 5000],
    ids=["plain", "symbols", "colon-at", "percent", "digits", "long"],
)
@pytest.mark.parametrize(
    "wrap", ["{}", 'URL="{}"', "a\\n{}", "curl '{}' -v", '{{"a":"http://h:80","b":"{}"}}']
)
def test_url_password_is_redacted_in_every_shape(scheme: str, password: str, wrap: str) -> None:
    out = redact(wrap.format(f"{scheme}://user:{password}@host/db"))
    assert password not in out
    assert password[-5:] not in out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"Authorization: Basic {BASIC}", "Authorization: Basic [REDACTED]"),
        ("Authorization: Basic admin:hunter2", "Authorization: Basic [REDACTED]"),
        ("Authorization: Basic dTpw", "Authorization: Basic [REDACTED]"),
        ("Authorization: Basic hunter22", "Authorization: Basic [REDACTED]"),
        # Not UTF-8 once decoded, so only the header gives these away.
        (r"Authorization: Basic avZyZzpw5DU1d\/ZyZA==", "Authorization: Basic [REDACTED]"),
        (r"Authorization: Basic abcd\/efgh", "Authorization: Basic [REDACTED]"),
        (f"Authorization: Basic\n {BASIC}", "Authorization: Basic\n [REDACTED]"),
        (f'Authorization: Basic "{BASIC}"', 'Authorization: Basic "[REDACTED]"'),
        (f"Authorization: Basic: {BASIC}", "Authorization: Basic: [REDACTED]"),
        (f"Authorization: Basic <{BASIC}>", "Authorization: Basic <[REDACTED]>"),
        (f"the header is Basic {BASIC}.", "the header is Basic [REDACTED]."),
        ("Basic dXNlcjpwYXNz", "Basic [REDACTED]"),
        ("Basic dTo6cA==", "Basic [REDACTED]"),
    ],
)
def test_basic_credential_exact_outputs(text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "pair",
    [
        "user:password123",
        ":personal-access-token",
        "u:hunter2\n",
        "jörg:pä55wörd",
        # Its base64 has '/' and '+', and is not UTF-8 if the '+' is read as '/'.
        "u:xk€??>>??>>secret",
        "u:" + "p" * 5000,
    ],
    ids=["plain", "no-user", "newline", "utf-8", "slash-plus", "long"],
)
@pytest.mark.parametrize(
    ("slash", "plus", "equals"),
    [("/", "+", "="), (r"\/", "+", "="), (r"\\\/", "+", "="), (r"\u002F", r"\u002B", r"\u003d")],
)
@pytest.mark.parametrize(
    "shape",
    [
        "Basic C",
        "basic C",
        "Basic 'C'",
        r"Basic\nC",
        "Basic (C)",
        "Basic [{C}]",
        "basic=C",
        "Authorization: Basic C",
        "curl -H 'Authorization: Basic C' https://host",
        '{"Authorization":"Basic C"}',
        r"{\"Authorization\": \"Basic C\"}",
        "headers['Authorization'] = 'Basic C'",
        "HTTP_AUTHORIZATION=Basic C",
        r"GET /\nProxy-Authorization: Basic C",
        "token: Basic C",
        "auth = 'Basic C'",
    ],
)
def test_basic_credential_is_redacted_in_every_shape(
    shape: str, slash: str, plus: str, equals: str, pair: str
) -> None:
    credential = base64.b64encode(pair.encode()).decode()
    credential = credential.replace("/", slash).replace("+", plus).replace("=", equals)
    # Comparing the whole output also catches a tail left after an escaped character.
    assert redact(shape.replace("C", credential)) == shape.replace("C", "[REDACTED]")


def test_overlapping_matches_leave_no_part_of_the_password() -> None:
    # The key=value match stops at ';', inside the URL's password.
    assert redact("password=postgres://u:first;second@h/db") == "[REDACTED]@h/db"


@pytest.mark.parametrize(
    "text",
    [
        "http://localhost:8080/path",
        "see http://example.com:8080/path@v2",
        "http://localhost:3000?email=a@b.com",
        "ssh://git@github.com:22/org/repo",
        "git@github.com:org/repo.git",
        "https://user@example.com",
        '{"api":"http://localhost:8080","name":"svc","owner":"jo@x.com"}',
        '{"api":"http://localhost","owner":"jo@x.com"}',
        r"{\"api\":\"http://localhost:8080\",\"owner\":\"jo@x.com\"}",
        "{api:'http://localhost:8080',owner:'jo@x.com'}",
        '<a href="http://localhost:8080">jo@x.com</a>',
        "[{url:http://localhost:8080},{owner:jo@x.com}]",
        "use Basic auth over HTTPS only",
        "Basic Authentication",
        "Basic Overview",
        "Basic Only",
        "basic JavaScript and TypeScript",
        "Authorization: Basic authentication is weak",
        "Authorization: Basic YOUR_CREDENTIALS_HERE",
        "Authorization: Basic <credentials>",
        "Authorization: Basic $CREDS",
        "Authorization: Basic ${CREDS_B64}",
        "Authorization: Basic {token1}",
        "Authorization: Basic <user:password>",
        "Authorization: Basic\nSomething happened here",
        "headers = {'Authorization': 'Basic ' + encoded}",
    ],
)
def test_urls_and_basic_without_a_credential_are_kept(text: str) -> None:
    assert redact(text) == text


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("x://", ""),
        ("basic ", ""),
        ("basic aaaaaaaa", "/"),
        ("basic aaaaaaaa", "u002b"),
        ("basic aaaaaaaa", "u003d"),
        ("authorization: basic a", ""),
    ],
)
def test_long_backslash_runs_stay_fast(start: str, end: str) -> None:
    text = start + "\\" * 100_000 + end
    began = time.monotonic()
    assert redact(text) == text
    assert time.monotonic() - began < 5


@pytest.mark.parametrize(
    "text",
    [
        f"token = getToken()\npassword = {VALUE}",
        f'token: getToken()\npassword: "{VALUE}"',
    ],
    ids=["equals", "colon"],
)
def test_unquoted_value_does_not_hide_the_assignment_on_the_next_escaped_line(text: str) -> None:
    assert VALUE not in redact(text)
    nested = json.dumps({"m": text})
    assert VALUE not in redact(nested)


@pytest.mark.parametrize("quote", ["", '"'], ids=["bare", "quoted"])
@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\n\t"], ids=["lf", "crlf", "lf_tab"])
@pytest.mark.parametrize(
    ("first", "second", "sign"),
    [
        ("token", "password", "="),
        ("token", "password", ":"),
        ("token", "password", ":="),
        # A longer name with ':=' is not covered, as README says.
        ("access_key", "secret_key", "="),
        ("access_key", "secret_key", ":"),
        ("DB_PASSWORD_PROD", "API_KEY_2", "="),
        ("DB_PASSWORD_PROD", "API_KEY_2", ":"),
    ],
)
def test_next_assignment_is_redacted_at_every_json_depth(
    first: str, second: str, sign: str, line_break: str, quote: str
) -> None:
    code = f"{first} {sign} getToken(){line_break}{second} {sign} {quote}{VALUE}{quote}"
    for text in [code, *nested_json(code)]:
        assert VALUE not in redact(text)


@pytest.mark.parametrize("sign", ["=", ": ", " := "], ids=["equals", "colon", "go"])
@pytest.mark.parametrize(
    ("value", "fragments"),
    [
        (r"first\nsecond", ["first", "second"]),
        (r"C:\new\temp99", ["C:", "new", "temp99"]),
        (r"ab\npassword", ["ab", "password"]),
    ],
    ids=["words", "windows_path", "ends_in_a_key_word"],
)
def test_value_holding_a_backslash_n_is_redacted_whole(
    value: str, fragments: list[str], sign: str
) -> None:
    line = f"before password{sign}{value} after"
    assert redact(line) == "before [REDACTED] after"
    for text in nested_json(line):
        redacted = redact(text)
        assert redacted.endswith(text[text.index(" after") :])
        for fragment in fragments:
            assert fragment not in redacted


@pytest.mark.parametrize(
    "unit",
    ["token=", "secret_key=", "TOKEN_2=", "token:=", "token = f()\\n"],
    ids=["key_word", "key_name", "suffixed_name", "go", "escaped_lines"],
)
def test_names_inside_one_long_value_stay_fast(unit: str) -> None:
    text = unit * (100_000 // len(unit))
    start = time.monotonic()
    redact(text)
    assert time.monotonic() - start < 5
