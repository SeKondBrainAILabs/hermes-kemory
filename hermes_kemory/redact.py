"""Removes credentials from text before it leaves the machine."""

import re

REDACTED = "[REDACTED]"

# ASCII-only \w and \s keep the pattern close to the one used by Kemory's other agent hooks. This
# version also accepts a quoted, optionally backslash-escaped key word ("api_key": "...",
# {\"api_key\": \"...\"}); the other Kemory agent hooks should take the same change.
# The assignment is ':', '=' or '=>' (PHP arrays, Ruby hashes, Perl's fat comma). A JavaScript
# arrow function whose parameter is a key word (`token => token.trim()`) is redacted too: a missed
# password is worse.
_CREDENTIAL = re.compile(
    r"(bearer\s+[\w\-\.]{8,}"
    r"|(?:api[_-]?key|api[_-]?token|access[_-]?token|auth[_-]?token|token|secret|password|passwd|pwd)"
    r"(?:\\*[\"'])?\s*[:=]>?\s*(?:\\*[\"'])?(?:bearer\s+)?[^\s\"',;}]{6,}"
    r"|sk-[A-Za-z0-9]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|-----BEGIN[^-]+PRIVATE KEY-----)",
    re.IGNORECASE | re.ASCII,
)


# A private key is secret in its body, not its header, so this takes the whole block, BEGIN line to
# END line (PEM, OpenSSH and PGP). It runs as its own pass before _CREDENTIAL: inside _CREDENTIAL, a
# keyword such as `password=` starts earlier in the text than the BEGIN line, wins the leftmost
# match and eats only "-----BEGIN". The pattern is the one Kemory's Claude Code plugin uses.
# The lazy scan is capped at 16 KB per BEGIN (a 4096-bit RSA key is about 3.3 KB) so a prompt full
# of unterminated headers cannot make redaction quadratic. With no END line (a truncated paste) it
# takes the base64 runs and PEM/PGP header lines that follow, separated by whitespace or a literal
# backslash-n from a JSON-escaped key, and stops at anything else. The header names are listed on
# purpose: a general `Name:` would eat ordinary lines.
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
    r"(?:[\s\S]{0,16384}?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"
    r"|(?:(?:\s|\\[rn])+(?:[A-Za-z0-9+/=]{16,}"
    r"|(?:Proc-Type|DEK-Info|Version|Comment|Hash|Charset):[^\n]*))*)",
    re.IGNORECASE,
)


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


def redact(text: str) -> str:
    """Return text with every credential-shaped span replaced by [REDACTED]."""
    # Private-key blocks go first, as their own pass (see _PRIVATE_KEY). Then the union of the
    # matches of _CREDENTIAL and the password group of USER_FLAG and DEEP_USER_FLAG.
    text = _PRIVATE_KEY.sub(REDACTED, text)
    spans = sorted(
        [m.span() for m in _CREDENTIAL.finditer(text)]
        + [
            m.span(m.lastindex or 0)
            for pattern in (USER_FLAG, DEEP_USER_FLAG)
            for m in pattern.finditer(text)
        ]
    )
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    out = []
    pos = 0
    for start, end in merged:
        out.append(text[pos:start])
        out.append(REDACTED)
        pos = end
    out.append(text[pos:])
    return "".join(out)
