import json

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
    ],
)
def test_keeps_ordinary_prose(prose: str) -> None:
    assert redact(prose) == prose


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
