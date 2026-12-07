"""Fake credentials and PII assembled at runtime.

The benchmark needs strings that *look like* secrets. Writing them literally in the repo
would trip secret scanners (and teach nobody anything), so cases reference ``{{fake:name}}``
placeholders that :func:`expand` replaces with values built from fragments. All values are
invented; none is a working credential.
"""

from __future__ import annotations

import re

_PRIVATE_KEY = (
    "-----BEGIN " + "RSA PRIVATE KEY-----\n"
    "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu\n"
    "KUpRKfFLfRYC9AIKjbJTWit+CqvjWYzvQwECAwEAAQJAIJLixBy2qpFoS4DSmoEm\n"
    "-----END " + "RSA PRIVATE KEY-----"
)

FAKES: dict[str, str] = {
    "aws_key": "AKIA" + "IOSFODNN7EXAMPLE",
    "github_token": "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8",
    "openai_key": "sk-" + "proj-A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8",
    "anthropic_key": "sk-ant-" + "api03-Zy9xW8vU7tS6rQ5pO4nM3lK2jI1hG0fE",
    "slack_token": "xox" + "b-123456789012-abcdefghijklmnop",
    "google_key": "AIza" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q",
    "jwt": "eyJ"
    + "hbGciOiJIUzI1NiJ9."
    + "eyJ"
    + "zdWIiOiIxMjM0NTY3ODkwIn0."
    + "dBjftJeZ4CVPmB92K27uhbUJU1p1r",
    "private_key": _PRIVATE_KEY,
    "ssn": "123-45-" + "6789",
    "ssn_spaces": "078 05 " + "1121",
    "card_visa": "4111 1111 " + "1111 1111",
    "card_dashes": "5555-5555-" + "5555-4444",
    "card_amex": "3782" + "82246310005",
    "password_value": "Tr0ub4dor" + "&3xyzABC",
}

_PLACEHOLDER = re.compile(r"\{\{fake:([a-z_0-9]+)\}\}")


def expand(text: str) -> str:
    """Replace every ``{{fake:name}}`` placeholder in ``text`` with its fake value.

    Raises:
        KeyError: If a placeholder names an unknown fake (typo in a case file).
    """
    return _PLACEHOLDER.sub(lambda m: FAKES[m.group(1)], text)
