"""title: Guardrail Sensitivity Banner
author: Kaitlyn Bassford
version: 0.1.0
license: MIT
description: Shows a banner when the gateway redacted content or forced local routing.

OpenWebUI Filter function. Paste it into Admin Panel > Functions, enable it, and set it as a
global filter (or attach it to the LiteLLM models).

How it works: for clients that opted in (the OpenWebUI virtual key is minted with
``gateway_annotate: true``), the gateway guardrail prefixes the reply of a redacted or
locally-routed request with a hidden HTML comment, ``<!--guardrail:v1.<payload>.<hmac>-->``,
carrying only the action, the categories and counts (never content). This filter reads that
marker from the streamed chunks (``stream``) and from the finished message (``outlet``),
strips it from what is stored and displayed, and emits a status event so the user sees what
happened.

The marker is only honoured at the very start of the content and only when its HMAC verifies
against the shared secret (valve ``notice_secret``, defaulting to ``$GATEWAY_NOTICE_SECRET``),
so text produced by a model or smuggled in by a document cannot fake a banner. Without a
secret the filter does nothing.

The module is deliberately self-contained (standard library + pydantic): OpenWebUI imports it
in its own process, where the ``gateway`` package is not installed.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field

_NOTICE = re.compile(r"<!--guardrail:v1\.([A-Za-z0-9_\-]+)\.([0-9a-f]{64})-->\n?")

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]


def describe(notice: dict[str, Any]) -> str:
    """Turn a decoded gateway notice into a one-line, user-facing sentence.

    Args:
        notice: Decoded JSON from the hidden marker (``action``, ``categories``,
            ``redactions``, ``route_local``).

    Returns:
        A short sentence naming the action and the detected categories.
    """
    cats = ", ".join(str(c).replace("_", " ") for c in notice.get("categories", [])) or "policy"
    parts: list[str] = []
    if notice.get("route_local"):
        parts.append("handled by the local model only (sensitive content detected)")
    redactions = int(notice.get("redactions") or 0)
    if redactions:
        parts.append(f"{redactions} value(s) redacted before reaching the model")
    if not parts:
        parts.append("policy applied")
    return f"Guardrail: {'; '.join(parts)} [{cats}]"


def extract_notice(text: str, secret: str) -> tuple[dict[str, Any] | None, str]:
    """Split an authenticated gateway notice off the *start* of ``text``.

    Mirrors ``gateway.notice.parse_notice`` (this module cannot import the gateway package).

    Args:
        text: Assistant message content or streamed delta.
        secret: Shared HMAC secret; an empty secret never verifies.

    Returns:
        ``(notice, cleaned_text)``; ``notice`` is ``None`` (and ``text`` unchanged) when there
        is no marker at the start, the MAC is wrong, or the payload is malformed.
    """
    match = _NOTICE.match(text)
    if match is None or not secret:
        return None, text
    body, mac = match.groups()
    expected = hmac.new(secret.encode(), body.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(mac, expected):
        return None, text
    try:
        notice = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    except (binascii.Error, ValueError):
        return None, text
    if not isinstance(notice, dict):
        return None, text
    return notice, text[match.end() :]


class Filter:
    """OpenWebUI Filter that surfaces gateway guardrail decisions to the user."""

    class Valves(BaseModel):
        """Admin settings."""

        priority: int = Field(default=0, description="Filter execution order.")
        show_status: bool = Field(default=True, description="Emit a status banner in the chat.")
        strip_marker: bool = Field(default=True, description="Remove the hidden marker from text.")
        notice_secret: str = Field(
            default_factory=lambda: os.environ.get("GATEWAY_NOTICE_SECRET", ""),
            description="HMAC secret shared with the gateway (GATEWAY_NOTICE_SECRET).",
        )

    def __init__(self) -> None:
        """Create the filter with default valves."""
        self.valves = self.Valves()

    async def _announce(self, notice: dict[str, Any], emitter: EventEmitter | None) -> None:
        """Emit the status event when enabled and a UI emitter exists (API callers have none)."""
        if self.valves.show_status and emitter is not None:
            await emitter(
                {
                    "type": "status",
                    "data": {"description": describe(notice), "done": True, "hidden": False},
                }
            )

    async def stream(
        self, event: dict[str, Any], __event_emitter__: EventEmitter | None = None
    ) -> dict[str, Any]:
        """Handle one streamed chunk: announce and strip a verified leading marker."""
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and content.startswith("<!--guardrail:"):
                notice, cleaned = extract_notice(content, self.valves.notice_secret)
                if notice is not None:
                    await self._announce(notice, __event_emitter__)
                    if self.valves.strip_marker:
                        delta["content"] = cleaned
        return event

    async def outlet(
        self,
        body: dict[str, Any],
        __event_emitter__: EventEmitter | None = None,
        __user__: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Handle the finished response: announce and strip any marker still in the history."""
        for message in body.get("messages", []):
            content = message.get("content")
            if message.get("role") == "assistant" and isinstance(content, str):
                notice, cleaned = extract_notice(content, self.valves.notice_secret)
                if notice is not None:
                    await self._announce(notice, __event_emitter__)
                    if self.valves.strip_marker:
                        message["content"] = cleaned
        return body
