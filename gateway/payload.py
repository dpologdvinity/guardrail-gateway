"""Extract every scannable string from a LiteLLM request body, and write redactions back.

The proxy hands the guardrail one ``data`` dict whose shape depends on the endpoint: chat
completions carry ``messages``; the Responses API carries ``input``/``instructions``;
text completions carry ``prompt``; Anthropic's Messages API has a top-level ``system`` plus
content blocks; tool calls hide text inside JSON ``arguments``. A guardrail that reads only
``messages`` silently skips the rest, so this module normalises all of them into an ordered
list of :class:`Item` (role + text) and remembers where each string lives so redacted text can
be written back in place.

Anything this module cannot interpret raises :class:`UnsupportedRequest`; the adapter then
applies ``fail_mode`` (block by default) instead of letting unscanned content through.
Images, audio and file parts cannot be scanned and are skipped (see SECURITY.md).

This module is pure: no I/O and no LiteLLM imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

Message = dict[str, Any]

# Canonical call kinds, keyed by the LiteLLM ``call_type`` values we understand. Async
# variants share the sync kind. Every other call type is unsupported (fail closed).
CHAT = "chat"
TEXT_COMPLETION = "text_completion"
RESPONSES = "responses"
ANTHROPIC = "anthropic_messages"
EMBEDDING = "embedding"
MODERATION = "moderation"
IMAGE = "image_generation"
SPEECH = "speech"

_CALL_KINDS: dict[str, str] = {
    "completion": CHAT,
    "acompletion": CHAT,
    "text_completion": TEXT_COMPLETION,
    "atext_completion": TEXT_COMPLETION,
    "responses": RESPONSES,
    "aresponses": RESPONSES,
    "anthropic_messages": ANTHROPIC,
    "aanthropic_messages": ANTHROPIC,
    "embedding": EMBEDDING,
    "aembedding": EMBEDDING,
    "moderation": MODERATION,
    "amoderation": MODERATION,
    "image_generation": IMAGE,
    "aimage_generation": IMAGE,
    "speech": SPEECH,
    "aspeech": SPEECH,
}

#: Kinds the local chat model can serve, i.e. where "route to the local model" is possible.
#: Any other kind with a route-local decision must be blocked instead.
LOCAL_ROUTABLE: frozenset[str] = frozenset({CHAT, RESPONSES, ANTHROPIC})

_ROLES = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "model": "assistant",
    "ai": "assistant",
    "tool": "tool",
    "function": "tool",
}

#: Metadata-ish keys skipped when walking an *unknown* structure generically.
_META_KEYS = frozenset({"type", "id", "tool_use_id", "call_id", "status", "role", "model"})
#: Block types that carry only binary or reasoning payloads (nothing to scan as text).
_OPAQUE_BLOCKS = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "input_audio",
        "audio",
        "file",
        "input_file",
        "document",
        "thinking",
        "redacted_thinking",
        "reasoning",
    }
)


class UnsupportedRequest(Exception):
    """The request has a shape or call type the guardrail cannot scan (fail closed)."""

    def __init__(self, reason: str) -> None:
        """Record a short, content-free reason (it is logged in the audit line)."""
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Item:
    """One scannable string.

    Attributes:
        role: ``system``, ``user``, ``assistant`` or ``tool`` (canonicalised).
        text: The string.
    """

    role: str
    text: str


@dataclass(slots=True)
class Extraction:
    """All scannable strings of one request plus the write-back locations.

    Attributes:
        kind: Canonical call kind (``chat``, ``responses``, ...).
        items: Items in conversation order (system text first where the API has it).
    """

    kind: str
    items: list[Item] = field(default_factory=list)
    _refs: list[tuple[Any, Any]] = field(default_factory=list)

    def add(self, role: str, container: Any, key: Any) -> None:
        """Register ``container[key]`` (a str) as a scannable item."""
        self.items.append(Item(role, container[key]))
        self._refs.append((container, key))

    def apply(self, texts: Sequence[str]) -> None:
        """Write ``texts`` (one per item, same order) back into the request body in place."""
        if len(texts) != len(self._refs):
            raise ValueError("texts must match the extracted items one-to-one")
        for (container, key), text in zip(self._refs, texts, strict=True):
            if container[key] != text:
                container[key] = text


def canonical_role(raw: Any) -> str:
    """Map a provider role name to ``system``/``user``/``assistant``/``tool``.

    Unknown roles are treated as ``user`` so they are scanned like untrusted input.
    """
    return _ROLES.get(raw, "user") if isinstance(raw, str) else "user"


def _walk(obj: Any, role: str, ex: Extraction, skip: frozenset[str] = frozenset()) -> None:
    """Register every string leaf in a JSON-like structure (``skip`` names dict keys to ignore)."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in skip:
                continue
            if isinstance(value, str):
                ex.add(role, obj, key)
            else:
                _walk(value, role, ex, skip)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            if isinstance(value, str):
                ex.add(role, obj, i)
            else:
                _walk(value, role, ex, skip)


def _text_or_parts(container: Any, key: str, role: str, ex: Extraction) -> None:
    """Register a ``str`` or a list of text parts stored at ``container[key]``."""
    value = container.get(key)
    if value is None:
        return
    if isinstance(value, str):
        ex.add(role, container, key)
        return
    if not isinstance(value, list):
        raise UnsupportedRequest(f"unsupported_{key}_type")
    for i, part in enumerate(value):
        if isinstance(part, str):
            ex.add(role, value, i)
        elif isinstance(part, dict):
            _block(part, role, ex)
        else:
            raise UnsupportedRequest(f"unsupported_{key}_part")


def _block(block: dict[str, Any], role: str, ex: Extraction) -> None:
    """Register the text in one content block (OpenAI part, Anthropic block, Responses part)."""
    kind = block.get("type")
    if isinstance(kind, str) and kind in _OPAQUE_BLOCKS:
        return
    if kind == "tool_use":  # Anthropic: model-written tool arguments
        _walk(block.get("input"), "assistant", ex)
        return
    if kind == "tool_result":  # Anthropic: tool output returned as a user turn
        _text_or_parts(block, "content", "tool", ex)
        return
    if isinstance(block.get("text"), str):
        ex.add(role, block, "text")
        return
    if kind in (None, "text", "input_text", "output_text", "refusal"):
        return  # a text part without text
    _walk(block, role, ex, _META_KEYS)  # unknown block type: scan every string in it


def _tool_arguments(msg: Message, ex: Extraction) -> None:
    """Register tool-call argument strings (``tool_calls[].function.arguments``)."""
    calls = msg.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        raise UnsupportedRequest("unsupported_tool_calls_type")
    for call in calls or []:
        fn = call.get("function") if isinstance(call, dict) else None
        if isinstance(fn, dict):
            _walk_args(fn, ex)
    legacy = msg.get("function_call")
    if isinstance(legacy, dict):
        _walk_args(legacy, ex)


def _walk_args(fn: dict[str, Any], ex: Extraction) -> None:
    """Register ``fn['arguments']`` (a JSON string, or a dict from lenient clients)."""
    args = fn.get("arguments")
    if isinstance(args, str):
        ex.add("assistant", fn, "arguments")
    elif args is not None:
        _walk(args, "assistant", ex)


def _chat(data: dict[str, Any], ex: Extraction) -> None:
    """Chat completions: ``messages`` including tool-call arguments."""
    messages = data.get("messages")
    if messages is None:
        return
    if not isinstance(messages, list):
        raise UnsupportedRequest("messages_not_a_list")
    for msg in messages:
        if not isinstance(msg, dict):
            raise UnsupportedRequest("message_not_an_object")
        role = canonical_role(msg.get("role"))
        _text_or_parts(msg, "content", role, ex)
        _tool_arguments(msg, ex)


def _prompt_like(data: dict[str, Any], key: str, role: str, ex: Extraction) -> None:
    """A ``str`` or list of ``str`` field (completion ``prompt``, embedding ``input``).

    Token-id arrays (lists of ints) are skipped: there is no text to scan.
    """
    value = data.get(key)
    if value is None:
        return
    if isinstance(value, str):
        ex.add(role, data, key)
        return
    if not isinstance(value, list):
        raise UnsupportedRequest(f"unsupported_{key}_type")
    for i, entry in enumerate(value):
        if isinstance(entry, str):
            ex.add(role, value, i)
        elif isinstance(entry, int) or (
            isinstance(entry, list) and all(isinstance(t, int) for t in entry)
        ):
            continue  # token ids: no text
        else:
            raise UnsupportedRequest(f"unsupported_{key}_entry")


def _responses(data: dict[str, Any], ex: Extraction) -> None:
    """Responses API: ``instructions`` plus ``input`` (string or list of items)."""
    if isinstance(data.get("instructions"), str):
        ex.add("system", data, "instructions")
    value = data.get("input")
    if value is None:
        return
    if isinstance(value, str):
        ex.add("user", data, "input")
        return
    if not isinstance(value, list):
        raise UnsupportedRequest("unsupported_input_type")
    for i, item in enumerate(value):
        if isinstance(item, str):
            ex.add("user", value, i)
        elif isinstance(item, dict):
            _responses_item(item, ex)
        else:
            raise UnsupportedRequest("unsupported_input_item")


def _responses_item(item: dict[str, Any], ex: Extraction) -> None:
    """One Responses input item: message, function call, function output, or unknown."""
    kind = item.get("type")
    if kind == "function_call":
        _walk_args(item, ex)
    elif kind == "function_call_output":
        output = item.get("output")
        if isinstance(output, str):
            ex.add("tool", item, "output")
        else:
            _walk(output, "tool", ex, _META_KEYS)
    elif kind in (None, "message") or "role" in item:
        role = canonical_role(item.get("role"))
        _text_or_parts(item, "content", role, ex)
    elif kind not in _OPAQUE_BLOCKS:
        _walk(item, "user", ex, _META_KEYS)


def _anthropic(data: dict[str, Any], ex: Extraction) -> None:
    """Anthropic Messages API: top-level ``system`` plus ``messages`` with content blocks."""
    _text_or_parts(data, "system", "system", ex)
    _chat(data, ex)


def _simple(key: str, role: str = "user") -> Any:
    """Build an extractor for an endpoint whose text lives in one string/list field."""

    def extract(data: dict[str, Any], ex: Extraction) -> None:
        _prompt_like(data, key, role, ex)

    return extract


_EXTRACTORS: dict[str, Any] = {
    CHAT: _chat,
    TEXT_COMPLETION: _simple("prompt"),
    RESPONSES: _responses,
    ANTHROPIC: _anthropic,
    EMBEDDING: _simple("input"),
    MODERATION: _simple("input"),
    IMAGE: _simple("prompt"),
    SPEECH: _simple("input"),
}


def call_kind(call_type: str) -> str:
    """Return the canonical kind for a LiteLLM ``call_type``.

    Raises:
        UnsupportedRequest: For call types this guardrail cannot scan.
    """
    kind = _CALL_KINDS.get(call_type)
    if kind is None:
        raise UnsupportedRequest(f"unsupported_call_type:{call_type}")
    return kind


def extract(data: dict[str, Any], call_type: str) -> Extraction:
    """Collect every scannable string of a request, in conversation order.

    Args:
        data: The proxy request body. Strings are referenced, not copied, so
            :meth:`Extraction.apply` edits ``data`` in place.
        call_type: LiteLLM call type (``acompletion``, ``aresponses``, ...).

    Returns:
        The extraction.

    Raises:
        UnsupportedRequest: Unknown call type or a body shape that cannot be interpreted.
    """
    kind = call_kind(call_type)
    ex = Extraction(kind)
    _EXTRACTORS[kind](data, ex)
    return ex
