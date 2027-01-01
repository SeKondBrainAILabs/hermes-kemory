"""Removes credentials from text before it leaves the machine."""

import base64
import re
from collections.abc import Iterator

REDACTED = "[REDACTED]"

# The words that mark the value assigned to them as a secret.
_KEY_WORD = (
    r"(?:api[_-]?key|api[_-]?token|access[_-]?token|auth[_-]?token"
    r"|token|secret|password|passwd|pwd)"
)
# The closing quote of a quoted key word, and the value after the assignment sign.
_KEY_QUOTE = r"(?:\\*[\"'])?"
_VALUE_START = r"(?:\\*[\"'])?(?:bearer\s+)?"
_VALUE_CHAR = r"[^\s\"',;}]"
_VALUE = _VALUE_START + _VALUE_CHAR + r"{6,}"
# For patterns passed to _assignment_spans: six characters of the value are only looked ahead at,
# and _VALUE_REST then finds where it ends.
_VALUE_AHEAD = _VALUE_START + r"(?=" + _VALUE_CHAR + r"{6})"
_VALUE_REST = re.compile(_VALUE_CHAR + r"+", re.ASCII)
# What follows a key name: the assignment sign, then the value.
_SEPARATOR = _KEY_QUOTE + r"\s*[:=]>?\s*"
_ASSIGNED = _SEPARATOR + _VALUE

# ASCII-only \w and \s keep the pattern close to the one used by Kemory's other agent hooks. This
# version also accepts a quoted, optionally backslash-escaped key word ("api_key": "...",
# {\"api_key\": \"...\"}); the other Kemory agent hooks should take the same change.
# The assignment is ':', '=' or '=>' (PHP arrays, Ruby hashes, Perl's fat comma). A JavaScript
# arrow function whose parameter is a key word (`token => token.trim()`) is redacted too: a missed
# password is worse.
_CREDENTIAL = re.compile(
    r"(bearer\s+[\w\-\.]{8,}"
    r"|" + _KEY_WORD + _ASSIGNED + r"|sk-[A-Za-z0-9]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|-----BEGIN[^-]+PRIVATE KEY-----)",
    re.IGNORECASE | re.ASCII,
)

# Longer names, where the separator does not directly follow a word of _KEY_WORD. The two patterns
# below use the same name list as Kemory's Claude Code plugin. They are not branches of
# _CREDENTIAL: a branch would win the leftmost match and could take a following name as its value,
# leaving that name's secret in clear. Names ending in a kind of key, in any case
# (AWS_SECRET_ACCESS_KEY, privateKey):
_KEY_NAME = re.compile(
    r"(?:secret[a-z0-9_-]{0,24}?key|private[_-]?key|access[_-]?key|account[_-]?key)"
    + _SEPARATOR
    + _VALUE_AHEAD,
    re.IGNORECASE | re.ASCII,
)

# A key word with a suffix (DB_PASSWORD_PROD, SECRET_KEY_BASE). Case-sensitive on purpose, so that
# lower-case settings such as token_count stay. A TOKEN name with a digits-only value is a count or
# a limit (TOKEN_COUNT=123456) and stays too.
_SUFFIX = r"(?:[0-9]{1,4}(?:_[A-Z0-9]{1,16}){0,6}|(?:_[A-Z0-9]{1,16}){1,6})"
_SUFFIXED_NAME = re.compile(
    r"(?:(?:API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|ACCOUNT_?KEY|SECRET|PASSWORD|PASSWD|PWD)"
    + _SUFFIX
    + r"|TOKEN"
    + _SUFFIX
    + r"(?!"
    + _SEPARATOR
    + _KEY_QUOTE
    + r"[0-9]{1,64}(?![^\s\"',;}\\])))"
    + _SEPARATOR
    + _VALUE_AHEAD,
    re.ASCII,
)

# In nested JSON a line break is written as backslashes and a letter, which the \s* above does not
# cross. This is a second pattern, not a wider _CREDENTIAL: crossing breaks there would make
# `token =\n password = <value>` take "password" as the value of "token" and leave the real one.
# A line break has 1, 2, 4, 8 and 16 backslashes at JSON levels 1 to 5, hence the cap of 32; the cap
# on the whole run keeps long inputs fast.
_BREAK = r"(?:\s|\\{1,32}[nrt]){0,256}"
_NESTED_SEPARATOR = _KEY_QUOTE + _BREAK + r"[:=]>?" + _BREAK
_NESTED_ASSIGNMENT = re.compile(
    _KEY_WORD + _NESTED_SEPARATOR + _VALUE_AHEAD,
    re.IGNORECASE | re.ASCII,
)

# _VALUE stops at the first space, so a quoted value is also taken whole, up to its closing quote,
# which stays in the text. The value is only looked ahead at: a match that consumed it would hide a
# later key word, as in `read -p "Password: " pw; SECRET="..."`, where the label's closing quote
# reads as an opening one. So after a quoted label such as print("token: ") the text up to the next
# such quote on that line is redacted too, because a missed password is worse.
# The value is compared with the opening quote at every character, so both are capped to keep long
# inputs fast. A quote has 1, 3, 7 and 15 backslashes at JSON levels 1 to 4, hence the cap of 16.
_QUOTED_VALUE = re.compile(
    _KEY_WORD + _NESTED_SEPARATOR + r"(?=(?P<open>\\{0,16}[\"'])(?P<value>"
    # A plain quote: \" and the other kind of quote are part of the value.
    r"(?<!\\[\"'])(?:(?!(?P=open))[^\\\n]|\\[^\n]){6,4096}"
    # An escaped quote, as in JSON inside a string.
    r"|(?:(?!(?<!\\)(?P=open))[^\n]){6,4096}(?<!\\)"
    # Otherwise up to the first such quote.
    r"|(?:(?!(?P=open))[^\n]){6,4096}"
    r")(?P=open))",
    re.IGNORECASE | re.ASCII,
)

# Go's short declaration, password := "...". The value may sit inside a []byte(...), [N]byte(...),
# []rune(...) or string(...) conversion, two deep. It is its own pattern because ':=' in the shared
# separator leaks a value nested in the declared one: token := &oauth2.Token{AccessToken: "..."}
# would match from 'token' and end after 'AccessToken:'. The lookahead keeps a declared name on the
# next line from being taken as the value. The '+' after the second _BREAK makes it possessive, so
# an escaped line break is not given back and the lookahead holds in nested JSON.
_GO_CONVERSION = r"(?:(?:(?:\[[0-9]{0,8}\](?:byte|rune)|string)\(" + _BREAK + r"){1,2})?"
_GO_DECLARATION = re.compile(
    _KEY_WORD
    + _KEY_QUOTE
    + _BREAK
    + r":="
    + _BREAK
    + r"+(?!\w{1,64}"
    + _BREAK
    + r":=)"
    + _GO_CONVERSION
    + _VALUE_AHEAD,
    re.IGNORECASE | re.ASCII,
)


# A private key is secret in its body, not its header, so this takes the whole block, BEGIN line to
# END line (PEM, OpenSSH and PGP). It runs as its own pass before _CREDENTIAL: inside _CREDENTIAL, a
# keyword such as `password=` starts earlier in the text than the BEGIN line, wins the leftmost
# match and eats only "-----BEGIN". The pattern is the one Kemory's Claude Code plugin uses.
# The lazy scan is capped at 16 KB per BEGIN (a 4096-bit RSA key is about 3.3 KB) so a prompt full
# of unterminated headers cannot make redaction quadratic. With no END line (a truncated paste) it
# takes the base64 runs and PEM/PGP header lines that follow, separated by whitespace or the escaped
# line breaks of a JSON-escaped key (up to 32 backslashes, as above), and stops at anything else.
# The header names are listed on purpose: a general `Name:` would eat ordinary lines.
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
    r"(?:[\s\S]{0,16384}?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
    r"|(?:(?:\s|\\{1,32}[rn])+(?:[A-Za-z0-9+/=]{16,}"
    r"|(?:Proc-Type|DEK-Info|Version|Comment|Hash|Charset):[^\n]*))*)",
    re.IGNORECASE,
)


# The end of an escape: \n, \r, \t or \uXXXX from JSON, or a percent-escape (%3D, %3d). Its last
# character can be a letter, so \b or (?<![a-z]) alone refuses a name that follows it.
_AFTER_ESCAPE = r"(?<=\\[nrt])|(?<=\\u[0-9A-Fa-f]{4})|(?<=%[0-9A-Fa-f]{2})"

# An Authorization header up to its scheme word.
# (?<![a-z]) instead of \b lets HTTP_AUTHORIZATION and PROXY_AUTHORIZATION (WSGI/CGI env, Django
# request.META, PHP $_SERVER) match, and the name also matches right after an escape. A quote may
# have up to 32 backslashes before it (JSON nested in JSON: each level adds more). The separator
# accepts ':', '=', '=>' (Ruby/PHP), an optional ']' after a quoted subscript
# (headers['Authorization'] =), ',' after a quoted name (Java setRequestProperty) and whitespace
# before a quote (nginx proxy_set_header, Apache RequestHeader). ':=' (Go) is accepted too.
# Whitespace is [ \t] so a match never crosses a line.
_AUTH_HEADER = (
    r"(?i)(?:(?<![a-z])|" + _AFTER_ESCAPE + r")authorization"
    r'(?:\\{0,32}["\']?\]?[ \t]{0,16}(?::=|[:=]>?)|\\{0,32}["\'][ \t]{0,16},'
    r'|[ \t]{1,16}(?=\\{0,32}["\']))'
    r'[ \t]{0,16}\\{0,32}["\']?'
)

# The credential in an Authorization: Token header (Django REST Framework, GitHub's classic
# tokens). It is its own pattern, not a branch of _CREDENTIAL: a branch there would win the
# leftmost match and swallow a following keyword match. Only group 1, the value, is redacted, so
# the header name and scheme stay readable. The value may not start with $, < or {, and it needs a
# digit, '=', a ':' with more after it, or a lowercase letter followed later by an uppercase one
# (case-sensitive), because 'token' starts ordinary sentences: 'token expired:' and
# 'token missing/invalid' stay. Both lookahead branches use classes that cannot backtrack into
# each other, so the scan is linear. The final {5,} is uncapped: a 512 cap leaves the tail of a
# longer token in clear. It is one greedy run at the end of the pattern, so the scan stays linear;
# every other quantifier is bounded.
AUTH_TOKEN = re.compile(
    _AUTH_HEADER + r"token[ \t]{1,16}"
    r'(?=[^\s"\'\\,;]{0,511}(?:[0-9=]|:[^\s"\'\\,;])'
    r'|(?-i:[^\s"\'\\,;a-z]{0,511}[a-z][^\s"\'\\,;A-Z]{0,510}[A-Z]))'
    r'([^\s"\'\\,;$<{][^\s"\'\\,;]{5,})'
)

# Keys with '-' or '_' inside (sk-proj-, sk-ant-, sk-svcacct-) and GitHub fine-grained tokens. They
# are not branches of _CREDENTIAL: the leftmost match wins, so in `sk-prod-db-password: <value>` the
# key shape would take the name and leave the value.
# The word boundary leaves names such as task- and disk- alone; the lookbehinds add back a key that
# directly follows an escaped newline, a \uXXXX escape or a percent escape. ASCII-only, so that a
# key directly after CJK text still has a boundary before it.
# Two limits: an `sk-` key with a dash that is glued to a letter, digit or underscore stays (except
# after those escapes), and an ordinary dashed name with 16 or more characters after `sk-`, such as
# sk-learn-compatible-estimator, is redacted.
_SK_DASHED = re.compile(
    r"(?:\b|" + _AFTER_ESCAPE + r")sk-[A-Za-z0-9_-]{16,}", re.IGNORECASE | re.ASCII
)
_GITHUB_PAT = re.compile(r"github_pat_[A-Za-z0-9]{16,}_[A-Za-z0-9]{32,}")


# Whitespace in JSON nested inside JSON strings, where a line break or tab shows as \n, \r or
# \t behind one or more backslashes.
_DEEP_SPACE = r"(?:\s|\\{1,32}[nrt])"

# The password in a user:password argument of -u, -U, --user or --proxy-user
# (curl and the like), on any command: aliases, $CURL and prose leak it too.
# The flag ends a short cluster (-sSu), takes spaces, '=' or list commas before
# the value, or has it glued on (-uadmin:pw). Only the password is redacted:
# redact() takes the one group that matched, chosen by how the value is quoted
# (JSON-escaped quote, double, single, or none before the user name). A quote
# glued to the flag must be followed by a user name character, or the closing
# quote of "-u" would read as an opening one and take the prose after it.
# Left alone: uid:gid numbers, and in place of the password a '//' (URL) or a
# reference ($(...), ${...}, a whole $UPPER_CASE, <name>, {name}). It is its
# own pattern, not a branch of _CREDENTIAL: a branch there would win the leftmost
# match and leak a later secret. The flags are case-sensitive, and every
# quantifier is bounded: redact() runs on raw prompts in prefetch.
#
# DEEP_USER_FLAG is the same pattern for JSON nested in JSON (see _DEEP_SPACE):
# up to 32 backslashes before the argument's quotes, and escaped line breaks in
# a list. redact() takes the union, so USER_FLAG's matches stay as they are.
#
# Any command's -u counts, so the text after the first ':' also goes from
# harmless values such as docker's -u node:node or rsync -avu host:/path.
# Best-effort, these still pass: a key as the user name with an empty password,
# an all-digit pair, a password shaped like one of the references above or
# starting with '//', unusual quoting or backslash escapes, other joins (a
# line break, a space after '='), a value glued to a cluster, more than 8
# letters before the u, a user name over 256 characters and the part of a
# password past 4096.
_ARG_END = r'(?![^\s"\'`\\])'


# esc: the backslashes an escaped double quote must have; opt: the ones a quote
# may have; gap: the space after a comma in an argument list.
def _user_flag(esc: str, opt: str, gap: str) -> re.Pattern[str]:
    not_ref = (
        r"(?!//|" + opt + r'["\']?(?:\$[({]'
        r"|(?:\$[A-Z_][A-Z0-9_]{0,63}|<[^<>\s]{1,64}>|\{[^{}\s]{1,64}\})" + _ARG_END + r"))"
    )
    return re.compile(
        # The flag, not the tail of a longer word; it may follow a literal \n.
        r"(?:(?<![\w-])|(?<=\\[nrt]))"
        r"(?:(?:-[A-Za-z0-9]{0,8}[uU]|--(?:proxy-)?user)"
        r"(?:[ \t]{1,16}|=|" + opt + r'["\'][ \t]{0,16},' + gap + r"(?=" + opt + r'["\'])'
        r"|(?=" + opt + r'["\'][\w$.@%+-]))'
        r"|-[uU](?=[A-Za-z0-9$:]))"
        r"(?!" + opt + r'["\']?[0-9]{1,10}:[0-9]{1,10}' + _ARG_END + r")"
        # user:password inside one pair of quotes.
        r"(?:" + esc + r'"[^":\n]{0,256}:' + not_ref + r'([^"\n]{1,4096})'
        r'|"[^":\n]{0,256}:' + not_ref + r'((?:\\.|[^"\\\n]){1,4096})'
        r"|\\?'[^':\n]{0,256}:" + not_ref + r"([^'\n]{1,4096})"
        # No quote around the pair; the user name, the password or both may have
        # their own. The \"...\" form comes before \\. here, or \\. takes the
        # opening \" and a JSON-escaped quoted password loses only its first
        # word. The password's own \" keeps one backslash at any depth: \\.
        # takes the others in pairs.
        r"|(?:" + esc + r'"[^":\n]{0,256}' + esc + r'"'
        r'|"[^":\n]{0,256}"|\'[^\':\n]{0,256}\')?'
        r'[^\s:"\'`]{0,256}:' + not_ref + r'((?:\\"[^"\n]{1,4096}\\"|"(?:\\.|[^"\\\n]){1,4096}"'
        r'|\'[^\'\n]{1,4096}\'|\\.|[^\s"\'`\\]){1,4096}))'
    )


USER_FLAG = _user_flag(r"\\", r"\\?", r"\s{0,16}")
DEEP_USER_FLAG = _user_flag(r"\\{1,32}", r"\\{0,32}", _DEEP_SPACE + r"{0,16}")


# The password in scheme://user:password@host. Only group 1 is redacted, so scheme, user and host
# stay readable. A '/' may have backslashes before it (JSON). The password runs to the last '@'
# before whitespace, '/', '?' or '#', so one that holds '@' goes whole. _QUOTE_END is a closing
# quote and the punctuation after it, as in minified JSON: the user name and anything after the
# first '@' stop there, and a port (1-5 digits) followed by one is not a password. Without that,
# {"api":"http://localhost:8080","owner":"jo@x.com"} would lose everything from 8080 to jo.
# Its backslash run is capped because it is tried at every character: uncapped, it is quadratic.
_QUOTE_END = r"\\{0,32}[\"'`][,;:)\]}>]"
_URL_PASSWORD = re.compile(
    r":\\*/\\*/(?:(?!" + _QUOTE_END + r")[^\s:/])*:"
    r"(?!\d{1,5}(?:" + _QUOTE_END + r"|[)\]}>][,;:)\]}>]))"
    r"([^\s/?#@]+(?:@(?:(?!" + _QUOTE_END + r")[^\s/?#@])*)*)@"
)

# The credential in an "Authorization: Basic" header, base64 or plain user:password.
# The lookahead wants a digit, a symbol, or a lowercase letter with an uppercase one after it, so
# "Basic authentication" and "Basic YOUR_CREDENTIALS_HERE" stay; $, < and { start a placeholder.
# _ESCAPED is '/', '+' or '=' as some JSON encoders write them: \/, \u002b, \u003d.
_ESCAPED = r"\\+(?:/|u00(?:2[BbFf]|3[Dd]))"
_AUTH_BASIC = re.compile(
    _AUTH_HEADER + r"basic[ \t]+"
    r"(?=[^\s\"'\\,;]{0,511}(?:[0-9+/=:@!#%&*]|" + _ESCAPED + r")"
    r"|(?-i:[^\s\"'\\,;a-z]{0,511}[a-z][^\s\"'\\,;A-Z]{0,510}[A-Z]))"
    r"((?:[^\s\"'\\,;$<{]|" + _ESCAPED + r")(?:[^\s\"'\\,;]|" + _ESCAPED + r"){2,})"
)

# "Basic <base64>" with no header name before it, or with the value in quotes, in brackets, after a
# ':' or on the next line. _is_user_and_password then decides, so "basic JavaScript" stays. Values
# under 8 characters are skipped, because short words can decode too: "Only" is base64 for ":yr".
_BARE_BASIC = re.compile(
    r"(?i:(?:(?<![a-z0-9])|" + _AFTER_ESCAPE + r")basic)(?:[\s:=(\[{<]|\\*[\"'`]|\\+[nrt])+"
    r"((?:[A-Za-z0-9+/=]|" + _ESCAPED + r"){8,})"
)


def _unescape(match: re.Match[str]) -> str:
    """The character that a match of _ESCAPED stands for."""
    return {"b": "+", "d": "="}.get(match[0][-1].lower(), "/")


def _is_user_and_password(value: str) -> bool:
    """Whether a base64 value, JSON-escaped or not, decodes to user:password."""
    # One substitution: a pass per character would rescan a long backslash run from every position.
    value = re.sub(_ESCAPED, _unescape, value)
    try:
        return ":" in base64.b64decode(value, validate=True).decode()
    except ValueError:  # not base64, or not text
        return False


def _assignment_spans(pattern: re.Pattern[str], text: str) -> Iterator[tuple[int, int]]:
    """Yield each assignment's span, from its name to the end of its value."""
    # The match does not consume the value: in JSON-escaped text a value runs over \n into the next
    # line, and a consumed value would hide the name there. The end is remembered so that names
    # inside one long value do not each scan it again, which would be quadratic.
    end = 0
    for m in pattern.finditer(text):
        if m.end() >= end and (rest := _VALUE_REST.match(text, m.end())):
            end = rest.end()
        yield m.start(), end


def redact(text: str) -> str:
    """Return text with every credential-shaped span replaced by [REDACTED]."""
    text = _PRIVATE_KEY.sub(REDACTED, text)
    # All patterns search the same text and overlapping matches become one placeholder. Separate
    # .sub() passes would let one pattern's edit hide a match from the next.
    spans = sorted(
        [m.span() for m in _CREDENTIAL.finditer(text)]
        + list(_assignment_spans(_KEY_NAME, text))
        + list(_assignment_spans(_SUFFIXED_NAME, text))
        + list(_assignment_spans(_NESTED_ASSIGNMENT, text))
        + [(m.start(), m.end("value")) for m in _QUOTED_VALUE.finditer(text)]
        + list(_assignment_spans(_GO_DECLARATION, text))
        + [m.span() for m in _SK_DASHED.finditer(text)]
        + [m.span() for m in _GITHUB_PAT.finditer(text)]
        + [m.span(1) for m in AUTH_TOKEN.finditer(text)]
        + [m.span(1) for m in _URL_PASSWORD.finditer(text)]
        + [m.span(1) for m in _AUTH_BASIC.finditer(text)]
        + [m.span(1) for m in _BARE_BASIC.finditer(text) if _is_user_and_password(m[1])]
        + [
            m.span(m.lastindex or 0)
            for pattern in (USER_FLAG, DEEP_USER_FLAG)
            for m in pattern.finditer(text)
        ]
    )
    parts: list[str] = []
    pos = 0  # end of the last merged span
    for start, end in spans:
        if start >= pos:
            parts += [text[pos:start], REDACTED]
        pos = max(pos, end)
    return "".join(parts) + text[pos:]
