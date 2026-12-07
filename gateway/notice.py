"""Authenticated, opt-in response notice shared by the gateway and its consumers.

The gateway can prefix a reply with a hidden HTML comment so a UI (the OpenWebUI filter in
``openwebui/filters/sensitivity_banner.py``) can show "this request was redacted / handled
locally". Because that comment travels inside model output, it must not be forgeable by
whatever the model (or a prompt-injected document) writes. Format::

    <!--guardrail:v1.<base64url(json payload)>.<hex hmac-sha256>--> plus a newline

The HMAC key is a secret shared by the gateway and the consumer (``GATEWAY_NOTICE_SECRET``).
The marker is only honoured at the very start of the content, and only with a valid MAC.

The OpenWebUI filter ships its own copy of :func:`parse_notice` (it runs in another process
without this package); ``tests/test_filter.py`` checks the two stay compatible.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
from typing import Any

NOTICE_PREFIX = "<!--guardrail:v1."
NOTICE_SUFFIX = "-->"
_NOTICE = re.compile(r"<!--guardrail:v1\.([A-Za-z0-9_\-]+)\.([0-9a-f]{64})-->\n?")


def _mac(secret: str, body: str) -> str:
    """Return the hex HMAC-SHA256 of ``body`` under ``secret``."""
    return hmac.new(secret.encode(), body.encode("ascii"), hashlib.sha256).hexdigest()


def sign_notice(payload: dict[str, Any], secret: str) -> str:
    """Serialise and authenticate a notice payload.

    Args:
        payload: JSON-serialisable summary (action, categories, counts; never content).
        secret: Shared HMAC secret.

    Returns:
        The marker string including a trailing newline, ready to prefix to a reply.
    """
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    body = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{NOTICE_PREFIX}{body}.{_mac(secret, body)}{NOTICE_SUFFIX}\n"


def parse_notice(text: str, secret: str | None) -> tuple[dict[str, Any] | None, str]:
    """Split an authenticated notice off the *start* of ``text``.

    Args:
        text: Reply content (or the first streamed delta).
        secret: Shared HMAC secret. ``None`` skips verification (offline tooling only).

    Returns:
        ``(payload, remaining_text)``. ``payload`` is ``None`` and ``text`` is returned
        unchanged when there is no marker at the start, the MAC does not verify, or the
        payload is malformed.
    """
    match = _NOTICE.match(text)
    if match is None:
        return None, text
    body, mac = match.groups()
    if secret is not None and not hmac.compare_digest(mac, _mac(secret, body)):
        return None, text
    try:
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except (binascii.Error, ValueError):
        return None, text
    if not isinstance(payload, dict):
        return None, text
    return payload, text[match.end() :]
