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

# Keys with '-' or '_' inside (sk-proj-, sk-ant-, sk-svcacct-) and GitHub fine-grained tokens. They
# are not branches of _CREDENTIAL: the leftmost match wins, so in `sk-prod-db-password: <value>` the
# key shape would take the name and leave the value.
# The word boundary leaves names such as task- and disk- alone; the lookbehinds add back a key that
# directly follows an escaped newline, a \uXXXX escape or a percent escape. ASCII-only, so that a
# key directly after CJK text still has a boundary before it.
# Two limits: an `sk-` key with a dash that is glued to a letter, digit or underscore stays (except
# after those escapes), and an ordinary dashed name with 16 or more characters after `sk-`, such as
# sk-learn-compatible-estimator, is redacted.
_AFTER_ESCAPE = r"(?<=\\[nrt])|(?<=\\u[0-9A-Fa-f]{4})|(?<=%[0-9A-Fa-f]{2})"
_SK_DASHED = re.compile(
    r"(?:\b|" + _AFTER_ESCAPE + r")sk-[A-Za-z0-9_-]{16,}", re.IGNORECASE | re.ASCII
)
_GITHUB_PAT = re.compile(r"github_pat_[A-Za-z0-9]{16,}_[A-Za-z0-9]{32,}")


def redact(text: str) -> str:
    """Return text with every credential-shaped span replaced by [REDACTED]."""
    text = _PRIVATE_KEY.sub(REDACTED, text)
    # Every pattern reads the same text and overlapping matches are merged, so one pattern cannot
    # cut a match short or hide it from another.
    spans = sorted(
        match.span()
        for pattern in (_CREDENTIAL, _SK_DASHED, _GITHUB_PAT)
        for match in pattern.finditer(text)
    )
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    pieces: list[str] = []
    kept_from = 0
    for start, end in merged:
        pieces += (text[kept_from:start], REDACTED)
        kept_from = end
    pieces.append(text[kept_from:])
    return "".join(pieces)
