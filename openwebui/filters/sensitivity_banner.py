"""title: Guardrail Sensitivity Banner
author: Kaitlyn Bassford
version: 0.1.0
license: MIT
description: Shows a banner when the gateway redacted content or forced local routing.

OpenWebUI Filter function. Paste it into Admin Panel > Functions, enable it, and set it as a
global filter (or attach it to the LiteLLM models).

How it works: the gateway guardrail prefixes the reply of a redacted or locally-routed request
with a hidden HTML comment, ``<!--guardrail:{json}-->``, containing only the action, the
categories and counts (never content). This filter reads that marker from the streamed
chunks (``stream``) and from the finished message (``outlet``), strips it from what is stored
and displayed, and emits a status event so the user sees what happened.

The module is deliberately self-contained (standard library + pydantic): OpenWebUI imports it
in its own process, where the ``gateway`` package is not installed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field

_NOTICE = re.compile(r"<!--guardrail:(\{.*?\})-->\n?", re.DOTALL)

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


def extract_notice(text: str) -> tuple[dict[str, Any] | None, str]:
    """Split a hidden gateway notice off the front of ``text``.

    Args:
        text: Assistant message content or streamed delta.

    Returns:
        ``(notice, cleaned_text)``; ``notice`` is ``None`` when no valid marker is present
        (malformed markers are left in place rather than guessed at).
    """
    match = _NOTICE.search(text)
    if match is None:
        return None, text
    try:
        notice = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None, text
    if not isinstance(notice, dict):
        return None, text
    return notice, text[: match.start()] + text[match.end() :]


class Filter:
    """OpenWebUI Filter that surfaces gateway guardrail decisions to the user."""

    class Valves(BaseModel):
        """Admin settings."""

        priority: int = Field(default=0, description="Filter execution order.")
        show_status: bool = Field(default=True, description="Emit a status banner in the chat.")
        strip_marker: bool = Field(default=True, description="Remove the hidden marker from text.")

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
        """Handle one streamed chunk: announce and strip the marker if it is present."""
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and "<!--guardrail:" in content:
                notice, cleaned = extract_notice(content)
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
                notice, cleaned = extract_notice(content)
                if notice is not None:
                    await self._announce(notice, __event_emitter__)
                    if self.valves.strip_marker:
                        message["content"] = cleaned
        return body
