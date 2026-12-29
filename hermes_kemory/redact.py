"""Removes credentials from text before it leaves the machine."""

import re

REDACTED = "[REDACTED]"

# The words that mark the value assigned to them as a secret.
_KEY_WORD = (
    r"(?:api[_-]?key|api[_-]?token|access[_-]?token|auth[_-]?token"
    r"|token|secret|password|passwd|pwd)"
)
# The closing quote of a quoted key word, and the value after the assignment sign.
_KEY_QUOTE = r"(?:\\*[\"'])?"
_VALUE = r"(?:\\*[\"'])?(?:bearer\s+)?[^\s\"',;}]{6,}"

# ASCII-only \w and \s keep the pattern close to the one used by Kemory's other agent hooks. This
# version also accepts a quoted, optionally backslash-escaped key word ("api_key": "...",
# {\"api_key\": \"...\"}); the other Kemory agent hooks should take the same change.
# The assignment is ':', '=' or '=>' (PHP arrays, Ruby hashes, Perl's fat comma). A JavaScript
# arrow function whose parameter is a key word (`token => token.trim()`) is redacted too: a missed
# password is worse.
_CREDENTIAL = re.compile(
    r"(bearer\s+[\w\-\.]{8,}"
    r"|" + _KEY_WORD + _KEY_QUOTE + r"\s*[:=]>?\s*" + _VALUE + r"|sk-[A-Za-z0-9]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|-----BEGIN[^-]+PRIVATE KEY-----)",
    re.IGNORECASE | re.ASCII,
)

# In nested JSON a line break is written as backslashes and a letter, which the \s* above does not
# cross. This is a second pattern, not a wider _CREDENTIAL: crossing breaks there would make
# `token =\n password = <value>` take "password" as the value of "token" and leave the real one.
# A line break has 1, 2, 4, 8 and 16 backslashes at JSON levels 1 to 5, hence the cap of 32; the cap
# on the whole run keeps long inputs fast.
_BREAK = r"(?:\s|\\{1,32}[nrt]){0,256}"
_NESTED_ASSIGNMENT = re.compile(
    _KEY_WORD + _KEY_QUOTE + _BREAK + r"[:=]>?" + _BREAK + _VALUE,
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


def redact(text: str) -> str:
    """Return text with every credential-shaped span replaced by [REDACTED]."""
    text = _PRIVATE_KEY.sub(REDACTED, text)
    # Both patterns search the same text: replacing one's matches first would hide some of the
    # other's. Overlapping matches become one placeholder.
    spans = sorted(
        match.span()
        for pattern in (_CREDENTIAL, _NESTED_ASSIGNMENT)
        for match in pattern.finditer(text)
    )
    parts: list[str] = []
    end = 0
    for start, stop in spans:
        if start >= end:
            parts += [text[end:start], REDACTED]
        end = max(end, stop)
    return "".join(parts) + text[end:]
