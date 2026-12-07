"""Structured audit logging for guardrail decisions.

One JSON object per decision, written to the ``guardrail_gateway.audit`` logger (stdout) and
optionally an append-only file. By design a line records *that* something was detected and
*what the gateway did*, never the content that triggered it: no prompt text, no matched
substrings, no hashes of content (hashes of low-entropy secrets such as SSNs are reversible).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

from gateway.engine import Decision

AUDIT_LOGGER_NAME = "guardrail_gateway.audit"
_logger = logging.getLogger(AUDIT_LOGGER_NAME)


def configure_audit_logger(file_path: str | None = None) -> None:
    """Attach stdout (and optionally file) handlers to the audit logger, idempotently.

    Args:
        file_path: Optional path of a JSON-lines file to append to. Parent directory must
            exist and be writable.
    """
    if getattr(_logger, "_gateway_configured", False):
        return
    _logger.setLevel(logging.INFO)
    _logger.propagate = False  # keep audit lines out of LiteLLM's own log format
    formatter = logging.Formatter("%(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if file_path:
        handlers.append(logging.FileHandler(file_path, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)
        _logger.addHandler(handler)
    _logger._gateway_configured = True  # type: ignore[attr-defined]


def build_audit_record(
    decision: Decision,
    *,
    request_id: str,
    policy_version: str,
    requested_model: str | None,
    routed_model: str | None,
    user_id: str | None,
    message_count: int,
    input_chars: int,
    latency_ms: float,
    fail_mode: str,
    call_type: str | None = None,
    end_user_id: str | None = None,
    end_user_role: str | None = None,
    chat_id: str | None = None,
    key_alias: str | None = None,
) -> dict[str, Any]:
    """Build the audit record for one decision. Contains no request content.

    Args:
        decision: The engine decision.
        request_id: LiteLLM call id (or a generated id).
        policy_version: ``Policy.version`` in force.
        requested_model: Model alias the client asked for.
        routed_model: Model alias actually used after routing (``None`` if blocked).
        user_id: Authenticated LiteLLM user id, if any.
        message_count: Number of text items scanned (messages, parts-owning fields, ...).
        input_chars: Total characters scanned (a size, not content).
        latency_ms: Time spent in the guardrail.
        fail_mode: ``closed`` or ``open`` at decision time.
        call_type: LiteLLM call type of the request.
        end_user_id: Opaque end-user id forwarded by the UI (OpenWebUI ``X-OpenWebUI-User-Id``).
            Only trustworthy when the calling key is private to that UI.
        end_user_role: End-user role forwarded by the UI (``user``/``admin``).
        chat_id: Opaque conversation id forwarded by the UI.
        key_alias: Alias of the LiteLLM virtual key that made the call.

    Returns:
        A JSON-serialisable dict.
    """
    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event": "guardrail_decision",
        "request_id": request_id,
        "user_id": user_id,
        "key_alias": key_alias,
        "end_user_id": end_user_id,
        "end_user_role": end_user_role,
        "chat_id": chat_id,
        "call_type": call_type,
        "policy_version": policy_version,
        "action": decision.action.value,
        "categories": list(decision.categories),
        "rules": dict(decision.rule_counts),
        "redactions": decision.redactions,
        "injection_score": decision.injection_score,
        "classifier_score": decision.classifier_score,
        "requested_model": requested_model,
        "routed_model": routed_model,
        "message_count": message_count,
        "input_chars": input_chars,
        "latency_ms": round(latency_ms, 2),
        "fail_mode": fail_mode,
        "error": decision.error,
    }


def emit(record: dict[str, Any]) -> str:
    """Serialise ``record`` as one JSON line, log it, and return the line."""
    line = json.dumps(record, sort_keys=True, separators=(",", ":"))
    _logger.info(line)
    return line
