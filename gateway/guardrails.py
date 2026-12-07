"""LiteLLM adapter: ``CustomGuardrail`` pre-call hook running the policy engine.

Request flow inside the LiteLLM proxy::

    client -> auth -> GatewayGuardrail.async_pre_call_hook
                        1. scan messages (detectors)         [gateway.engine]
                        2. apply policy: block / redact / route_local
                        3. rewrite ``data["model"]`` for forced-local routing
                        4. emit one JSON audit line           [gateway.audit]
                     -> router -> model

Start-up is fail-closed: any problem loading the policy raises ``RuntimeError``. LiteLLM
catches ``ValueError``/``TypeError`` from a guardrail constructor, logs "starting WITHOUT this
guardrail" and carries on, so a plain pydantic ``ValidationError`` (a ``ValueError``) would
leave the proxy running with no guardrail at all.

Referenced from ``litellm/config.yaml`` as ``gateway.guardrails.GatewayGuardrail``.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from fastapi import HTTPException
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import CallTypesLiteral, LLMResponseTypes

from gateway.audit import build_audit_record, configure_audit_logger, emit
from gateway.classifier import make_litellm_classifier
from gateway.engine import Decision, InjectionClassifier, evaluate_items_async, failure
from gateway.notice import sign_notice
from gateway.payload import LOCAL_ROUTABLE, Extraction, UnsupportedRequest, extract
from gateway.policy import Action, Policy, load_policy

DEFAULT_POLICY_PATH = Path(__file__).with_name("policy.yaml")
NOTICE_SECRET_ENV = "GATEWAY_NOTICE_SECRET"  # noqa: S105 - env var name, not a credential

#: Request keys that could send a locally-routed request to another model on failure.
_FALLBACK_KEYS = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks", "models")
#: Identity headers forwarded by OpenWebUI (``ENABLE_FORWARD_USER_INFO_HEADERS``).
_USER_ID_HEADER = "x-openwebui-user-id"
_USER_ROLE_HEADER = "x-openwebui-user-role"
_CHAT_ID_HEADER = "x-openwebui-chat-id"
#: Header a client sends to ask for the response notice (key metadata can also opt in).
NOTICE_OPT_IN_HEADER = "x-guardrail-notice"
_SAFE_ID = re.compile(r"[A-Za-z0-9._:@\-]{1,128}")


def _headers(data: Mapping[str, Any]) -> dict[str, str]:
    """Return the request headers (lower-cased names) captured by the proxy, if any."""
    request = data.get("proxy_server_request")
    raw = request.get("headers") if isinstance(request, dict) else None
    if not isinstance(raw, Mapping):
        return {}
    return {str(k).lower(): v for k, v in raw.items() if isinstance(v, str)}


def _safe_id(value: str | None) -> str | None:
    """Return ``value`` if it looks like an opaque identifier, else ``None`` (log hygiene)."""
    return value if value is not None and _SAFE_ID.fullmatch(value) else None


def build_notice(decision: Decision, routed_model: str | None) -> dict[str, Any]:
    """Return the notice payload for a non-trivial decision (action, categories, counts only).

    Args:
        decision: The engine decision (never ``block``; blocked requests have no response).
        routed_model: Alias the request was routed to.
    """
    return {
        "action": decision.action.value,
        "categories": list(decision.categories),
        "redactions": decision.redactions,
        "route_local": decision.route_local,
        "model": routed_model,
    }


class GatewayGuardrail(CustomGuardrail):
    """Policy-driven guardrail for LiteLLM requests.

    Args (via ``litellm_params`` in config.yaml):
        policy_path: Path to the policy YAML. Defaults to ``$GATEWAY_POLICY`` then the
            bundled ``gateway/policy.yaml``.
        annotate_responses: Allow opted-in clients to receive an authenticated hidden notice
            on redacted/rerouted replies. Requires ``$GATEWAY_NOTICE_SECRET``.
    """

    def __init__(
        self,
        policy_path: str | None = None,
        annotate_responses: bool = False,
        classifier: InjectionClassifier | None = None,
        **kwargs: Any,
    ) -> None:
        """Load the policy and prepare the audit sink and optional classifier.

        Raises:
            RuntimeError: On any configuration problem. Deliberately *not* ``ValueError`` or
                ``TypeError``, which LiteLLM swallows and then starts without the guardrail.
        """
        try:
            path = policy_path or os.environ.get("GATEWAY_POLICY") or str(DEFAULT_POLICY_PATH)
            self.policy: Policy = load_policy(path)
            self.annotate_responses = annotate_responses
            self.notice_secret = os.environ.get(NOTICE_SECRET_ENV) or None
            if annotate_responses and self.notice_secret is None:
                raise RuntimeError(f"annotate_responses needs ${NOTICE_SECRET_ENV} to sign notices")
            self.classifier: InjectionClassifier | None = classifier
            if self.classifier is None and self.policy.injection.classifier.enabled:
                self.classifier = make_litellm_classifier(self.policy.injection.classifier)
            if self.policy.audit.enabled:
                configure_audit_logger(self.policy.audit.file)
            super().__init__(**kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"gateway guardrail failed to initialise ({type(exc).__name__}): {exc}. "
                "Refusing to start without it."
            ) from exc

    # ------------------------------------------------------------------ helpers

    def _wants_notice(self, data: Mapping[str, Any], user_api_key_dict: UserAPIKeyAuth) -> bool:
        """Return True if this request opted in to the response notice.

        Opt-in is the request header ``x-guardrail-notice: 1`` or the calling key's metadata
        ``gateway_annotate: true`` (set when the OpenWebUI key is minted).
        """
        if not self.annotate_responses or self.notice_secret is None:
            return False
        if _headers(data).get(NOTICE_OPT_IN_HEADER, "").strip().lower() in {"1", "true", "yes"}:
            return True
        meta = getattr(user_api_key_dict, "metadata", None)
        return isinstance(meta, dict) and meta.get("gateway_annotate") is True

    @staticmethod
    def _route_locally(data: dict[str, Any], local_model: str) -> None:
        """Force ``data`` onto the local model and strip anything that could reroute it."""
        data["model"] = local_model
        data["disable_fallbacks"] = True
        for key in _FALLBACK_KEYS:
            data.pop(key, None)

    # ------------------------------------------------------------------ pre-call

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, Any],
        call_type: CallTypesLiteral,
    ) -> dict[str, Any] | None:
        """Scan, redact, route or block a request before it reaches a model.

        Args:
            user_api_key_dict: Authenticated caller (``user_id``, ``key_alias``, key metadata).
            cache: LiteLLM cache (unused).
            data: Mutable request body; text fields and ``model`` may be rewritten.
            call_type: LiteLLM call type. Unsupported types are handled per ``fail_mode``.

        Returns:
            The (possibly rewritten) request body.

        Raises:
            HTTPException: 400 when policy blocks the request, when the guardrail errored or
                the call type is unsupported and ``fail_mode`` is ``closed``. The body never
                echoes request content.
        """
        started = time.perf_counter()
        requested = data.get("model")
        extraction: Extraction | None = None
        try:
            extraction = extract(data, call_type)
            decision = await evaluate_items_async(extraction.items, self.policy, self.classifier)
            if decision.route_local and extraction.kind not in LOCAL_ROUTABLE:
                # The local chat model cannot serve this endpoint (e.g. embeddings): refuse
                # rather than send sensitive text to the requested (possibly cloud) model.
                decision = replace(
                    decision,
                    action=Action.BLOCK,
                    block=True,
                    route_local=False,
                    redactions=0,
                    redact=False,
                    error="no_local_route_for_call_type",
                )
        except UnsupportedRequest as exc:
            decision = failure([], self.policy, exc.reason)

        routed: str | None = requested if not decision.block else None
        if not decision.block:
            if decision.route_local:
                routed = self.policy.routing.local_model
                self._route_locally(data, routed)
            if decision.redact and extraction is not None:
                extraction.apply(decision.texts)

        meta = data.get("metadata")
        if not isinstance(meta, dict):
            meta = data["metadata"] = {}
        meta.pop("gateway_notice", None)  # never trust a client-supplied notice
        meta["gateway_decision"] = {
            "action": decision.action.value,
            "categories": list(decision.categories),
            "redactions": decision.redactions,
            "routed_model": routed,
        }
        if (
            self.notice_secret is not None
            and decision.action.severity > 0
            and not decision.block
            and self._wants_notice(data, user_api_key_dict)
        ):
            meta["gateway_notice"] = sign_notice(build_notice(decision, routed), self.notice_secret)

        if self.policy.audit.enabled:
            headers = _headers(data)
            items = extraction.items if extraction is not None else []
            emit(
                build_audit_record(
                    decision,
                    request_id=str(data.get("litellm_call_id") or uuid.uuid4()),
                    policy_version=self.policy.version,
                    requested_model=requested if isinstance(requested, str) else None,
                    routed_model=routed,
                    user_id=getattr(user_api_key_dict, "user_id", None),
                    message_count=len(items),
                    input_chars=sum(len(i.text) for i in items),
                    latency_ms=(time.perf_counter() - started) * 1000,
                    fail_mode=self.policy.fail_mode,
                    call_type=str(call_type),
                    end_user_id=_safe_id(headers.get(_USER_ID_HEADER)),
                    end_user_role=_safe_id(headers.get(_USER_ROLE_HEADER)),
                    chat_id=_safe_id(headers.get(_CHAT_ID_HEADER)),
                    key_alias=_safe_id(getattr(user_api_key_dict, "key_alias", None)),
                )
            )

        if decision.block:
            if decision.error == "no_local_route_for_call_type":
                detail = "Request blocked: sensitive content cannot be served locally here."
            elif decision.error:
                detail = (
                    "Request blocked: guardrail unavailable or request not scannable (fail-closed)."
                )
            else:
                detail = f"Request blocked by guardrail policy ({', '.join(decision.categories)})."
            raise HTTPException(status_code=400, detail={"error": detail})
        return data

    # ---------------------------------------------------------------- post-call

    async def async_post_call_success_hook(
        self, data: dict[str, Any], user_api_key_dict: UserAPIKeyAuth, response: LLMResponseTypes
    ) -> LLMResponseTypes:
        """Prefix a non-streaming response with the signed notice, if one is pending."""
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
