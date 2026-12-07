"""Install and enable the sensitivity-banner filter through OpenWebUI's HTTP API.

Equivalent to Admin Panel > Functions > New function (paste the file), then enabling it and
marking it global. Idempotent: an existing function with the same id is updated in place.

Usage (the admin account must already exist): set ``OPENWEBUI_EMAIL`` and
``OPENWEBUI_PASSWORD`` (and ``OPENWEBUI_URL``, default ``http://localhost:3000``), then run
``python -m openwebui.install_filter``.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

FILTER_ID = "sensitivity_banner"
FILTER_PATH = Path(__file__).parent / "filters" / "sensitivity_banner.py"
Opener = Callable[..., Any]


def _call(
    opener: Opener,
    base: str,
    method: str,
    path: str,
    body: dict[str, Any] | None,
    token: str | None,
) -> tuple[int, Any]:
    """Send one JSON request; return ``(status, decoded body)`` (errors included)."""
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(  # noqa: S310 - operator-supplied http(s) URL
        f"{base.rstrip('/')}{path}",
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers=headers,
    )
    try:
        with opener(req, timeout=60) as resp:
            return int(resp.status), json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as err:
        return err.code, None


def install(base: str, email: str, password: str, opener: Opener = urllib.request.urlopen) -> None:
    """Create (or update), activate and globally enable the filter.

    Raises:
        RuntimeError: If sign-in or any API call is rejected.
    """
    status, auth = _call(
        opener, base, "POST", "/api/v1/auths/signin", {"email": email, "password": password}, None
    )
    if status != 200 or not isinstance(auth, dict) or "token" not in auth:
        raise RuntimeError(f"OpenWebUI sign-in failed (HTTP {status})")
    token = str(auth["token"])
    payload = {
        "id": FILTER_ID,
        "name": "Guardrail Sensitivity Banner",
        "meta": {"description": "Shows a banner when the gateway redacted or rerouted a request."},
        "content": FILTER_PATH.read_text(encoding="utf-8"),
    }
    status, _ = _call(opener, base, "POST", "/api/v1/functions/create", payload, token)
    if status != 200:  # already exists (or rejected): try an in-place update
        status, _ = _call(
            opener, base, "POST", f"/api/v1/functions/id/{FILTER_ID}/update", payload, token
        )
    if status != 200:
        raise RuntimeError(f"could not create or update the filter (HTTP {status})")
    _, state = _call(opener, base, "GET", f"/api/v1/functions/id/{FILTER_ID}", None, token)
    for flag, route in (("is_active", "toggle"), ("is_global", "toggle/global")):
        if not (isinstance(state, dict) and state.get(flag)):
            status, _ = _call(
                opener, base, "POST", f"/api/v1/functions/id/{FILTER_ID}/{route}", None, token
            )
            if status != 200:
                raise RuntimeError(f"could not set {flag} (HTTP {status})")


def main() -> int:
    """Entry point for ``python -m openwebui.install_filter``."""
    try:
        install(
            os.environ.get("OPENWEBUI_URL", "http://localhost:3000"),
            os.environ["OPENWEBUI_EMAIL"],
            os.environ["OPENWEBUI_PASSWORD"],
            urllib.request.urlopen,
        )
    except (KeyError, RuntimeError, OSError) as exc:
        sys.stderr.write(f"install_filter failed: {type(exc).__name__}: {exc}\n")
        return 1
    sys.stdout.write(f"installed and enabled the {FILTER_ID} filter (global)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
