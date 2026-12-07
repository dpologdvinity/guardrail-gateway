"""LiteLLM adapter: ``CustomGuardrail`` pre-call hook running the policy engine.

Request flow inside the LiteLLM proxy::

    client -> auth -> GatewayGuardrail.async_pre_call_hook
                        1. scan messages (detectors)         [gateway.engine]
                        2. apply policy: block / redact / route_local
                        3. rewrite ``data["model"]`` for forced-local routing
                        4. emit one JSON audit line           [gateway.audit]
                     -> router -> model

Referenced from ``litellm/config.yaml`` as ``gateway.guardrails.GatewayGuardrail``.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Any, cast

from fastapi import HTTPException
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import CallTypesLiteral, LLMResponseTypes

from gateway.audit import build_audit_record, configure_audit_logger, emit
from gateway.classifier import make_litellm_classifier
from gateway.engine import Decision, InjectionClassifier, evaluate_async
from gateway.policy import Policy, load_policy

DEFAULT_POLICY_PATH = Path(__file__).with_name("policy.yaml")
#: HTML comment prefixed to responses so the OpenWebUI filter can show a banner. It is
#: invisible in rendered markdown, so clients without the filter are unaffected.
NOTICE_PREFIX = "<!--guardrail:"
NOTICE_SUFFIX = "-->"


def build_notice(decision: Decision, routed_model: str | None) -> str:
    """Return the machine-readable response notice for a non-trivial decision.

    Args:
        decision: The engine decision (never ``block``; blocked requests have no response).
        routed_model: Alias the request was routed to.

    Returns:
        ``<!--guardrail:{json}-->`` with the action, categories and counts only.
    """
    payload = {
        "action": decision.action.value,
        "categories": list(decision.categories),
        "redactions": decision.redactions,
        "route_local": decision.route_local,
        "model": routed_model,
    }
    return f"{NOTICE_PREFIX}{json.dumps(payload, separators=(',', ':'))}{NOTICE_SUFFIX}\n"


def _text_length(messages: list[dict[str, Any]]) -> int:
    """Count characters in message text content (a size for the audit log)."""
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            total += sum(
                len(p["text"])
                for p in content
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            )
    return total


class GatewayGuardrail(CustomGuardrail):
    """Policy-driven guardrail for chat completions.

    Args (via ``litellm_params`` in config.yaml):
        policy_path: Path to the policy YAML. Defaults to ``$GATEWAY_POLICY`` then the
            bundled ``gateway/policy.yaml``.
        annotate_responses: Prefix responses to redacted/rerouted requests with a hidden
            notice comment for the OpenWebUI filter.
    """

    def __init__(
        self,
        policy_path: str | None = None,
        annotate_responses: bool = False,
        classifier: InjectionClassifier | None = None,
        **kwargs: Any,
    ) -> None:
        """Load the policy and prepare the audit sink and optional classifier."""
        path = policy_path or os.environ.get("GATEWAY_POLICY") or str(DEFAULT_POLICY_PATH)
        self.policy: Policy = load_policy(path)
        self.annotate_responses = annotate_responses
        self.classifier: InjectionClassifier | None = classifier
        if self.classifier is None and self.policy.injection.classifier.enabled:
            self.classifier = make_litellm_classifier(self.policy.injection.classifier)
        if self.policy.audit.enabled:
            configure_audit_logger(self.policy.audit.file)
        super().__init__(**kwargs)

    # ------------------------------------------------------------------ pre-call

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, Any],
        call_type: CallTypesLiteral,
    ) -> dict[str, Any] | None:
        """Scan, redact, route or block a chat request before it reaches a model.

        Args:
            user_api_key_dict: Authenticated caller (only ``user_id`` is read, for audit).
            cache: LiteLLM cache (unused).
            data: Mutable request body; ``messages`` and ``model`` may be rewritten.
            call_type: LiteLLM call type (unused; only chat completions are guarded).

        Returns:
            The (possibly rewritten) request body.

        Raises:
            HTTPException: 400 when policy blocks the request, or when the guardrail errored
                and ``fail_mode`` is ``closed``. The body never echoes request content.
        """
        started = time.perf_counter()
        messages: list[dict[str, Any]] = data.get("messages") or []
        requested = data.get("model")
        decision = await evaluate_async(messages, self.policy, self.classifier)

        routed: str | None = requested if not decision.block else None
        if decision.route_local and not decision.block:
            routed = self.policy.routing.local_model
            data["model"] = routed
        if decision.redact:
            data["messages"] = list(decision.messages)

        metadata = data.setdefault("metadata", {})
        metadata["gateway_decision"] = {
            "action": decision.action.value,
            "categories": list(decision.categories),
            "redactions": decision.redactions,
            "routed_model": routed,
        }
        if self.annotate_responses and decision.action.severity > 0 and not decision.block:
            metadata["gateway_notice"] = build_notice(decision, routed)

        if self.policy.audit.enabled:
            record = build_audit_record(
                decision,
                request_id=str(data.get("litellm_call_id") or uuid.uuid4()),
                policy_version=self.policy.version,
                requested_model=requested if isinstance(requested, str) else None,
                routed_model=routed,
                user_id=getattr(user_api_key_dict, "user_id", None),
                message_count=len(messages),
                input_chars=_text_length(messages),
                latency_ms=(time.perf_counter() - started) * 1000,
                fail_mode=self.policy.fail_mode,
            )
            emit(record)

        if decision.block:
            detail = (
                "Request blocked: guardrail unavailable (fail-closed)."
                if decision.error
                else f"Request blocked by guardrail policy ({', '.join(decision.categories)})."
            )
            raise HTTPException(status_code=400, detail={"error": detail})
        return data

    # ---------------------------------------------------------------- post-call

    async def async_post_call_success_hook(
        self, data: dict[str, Any], user_api_key_dict: UserAPIKeyAuth, response: LLMResponseTypes
    ) -> LLMResponseTypes:
        """Prefix a non-streaming response with the hidden notice, if one is pending."""
        notice: str | None = (data.get("metadata") or {}).get("gateway_notice")
        if notice:
            try:
                msg = cast("Any", response).choices[0].message
                msg.content = f"{notice}{msg.content or ''}"
            except (AttributeError, IndexError, TypeError):
                pass  # unexpected response shape: skip the cosmetic notice, never fail the call
        return response

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterator[Any],
        request_data: dict[str, Any],
    ) -> AsyncGenerator[Any, None]:
        """Prefix the first streamed content delta with the hidden notice, if pending."""
        notice: str | None = (request_data.get("metadata") or {}).get("gateway_notice")
        pending = notice is not None
        async for chunk in response:
            if pending:
                try:
                    delta = chunk.choices[0].delta
                    delta.content = f"{notice}{delta.content or ''}"
                    pending = False
                except (AttributeError, IndexError, TypeError):
                    pass  # chunk without a delta (e.g. usage chunk): try the next one
            yield chunk
