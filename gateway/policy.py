"""Typed, validated guardrail policy.

The policy is the single source of truth for *what to do* when a detector fires. Detectors
only report findings; this module decides how a finding category maps to an action. It is
loaded from ``gateway/policy.yaml`` and validated with pydantic so a typo in the file fails
at start-up instead of silently disabling a control.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Action(StrEnum):
    """What the gateway does with a request when a detector fires.

    Members are ordered by severity: ``BLOCK`` > ``ROUTE_LOCAL`` > ``REDACT`` > ``ALLOW``.
    """

    ALLOW = "allow"
    REDACT = "redact"
    ROUTE_LOCAL = "route_local"
    BLOCK = "block"

    @property
    def severity(self) -> int:
        """Return an integer where a larger value means a stricter action."""
        return _SEVERITY[self]


_SEVERITY: dict[Action, int] = {
    Action.ALLOW: 0,
    Action.REDACT: 1,
    Action.ROUTE_LOCAL: 2,
    Action.BLOCK: 3,
}


class Category(StrEnum):
    """Finding categories reported by the detectors."""

    INJECTION = "injection"
    SENSITIVE_MARKING = "sensitive_marking"
    SECRET = "secret"  # noqa: S105 - category name, not a credential
    PII = "pii"


#: Rule names produced by the injection detectors (kept in sync by a unit test).
_INJECTION_RULE_NAMES = frozenset(
    {
        "ignore_previous_instructions",
        "reveal_system_prompt",
        "role_override",
        "jailbreak_terms",
        "disable_safety",
        "chat_template_token",
        "chat_template_spoof",
        "exfiltration_instruction",
        "new_instructions_marker",
        "llm_classifier",
    }
)


#: Every rule name the detectors can emit. ``rule_overrides`` keys must come from this set so
#: a typo (``privte_key: block``) fails at start-up instead of silently doing nothing. A unit
#: test checks the detectors only emit names listed here.
KNOWN_RULES = frozenset(
    {
        *_INJECTION_RULE_NAMES,
        "control_marking",
        "ssn",
        "payment_card",
        "private_key",
        "aws_access_key",
        "github_token",
        "anthropic_key",
        "openai_key",
        "slack_token",
        "google_api_key",
        "jwt",
        "generic_credential_assignment",
    }
)


class _Strict(BaseModel):
    """Base model that rejects unknown keys so policy typos fail loudly."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ClassifierPolicy(_Strict):
    """Optional LLM classifier used to arbitrate ambiguous injection heuristics.

    The classifier receives raw user text, so ``model`` MUST be a local model. It only runs
    when the heuristic score falls in the grey zone (above zero but below the block threshold).
    """

    enabled: bool = False
    model: str = "ollama_chat/qwen2.5:0.5b"
    api_base: str = "http://ollama:11434"
    timeout_s: float = Field(default=10.0, gt=0)
    threshold: float = Field(default=0.7, ge=0, le=1)


class InjectionPolicy(_Strict):
    """Prompt-injection detection settings."""

    threshold: int = Field(
        default=3,
        ge=1,
        description="Per-message heuristic score at which to act (distinct-rule weight sum).",
    )
    score_system_prompts: bool = Field(
        default=False,
        description=(
            "Also score system/developer messages for injection. Off by default because "
            "operator system prompts legitimately say things like 'never reveal your prompt'."
        ),
    )
    classifier: ClassifierPolicy = ClassifierPolicy()


class RoutingPolicy(_Strict):
    """Model aliases used for routing decisions (must exist in ``litellm/config.yaml``)."""

    local_model: str = "local-qwen"


class AuditPolicy(_Strict):
    """Audit log sink settings. Audit lines never contain raw request content."""

    enabled: bool = True
    file: str | None = None


class Policy(_Strict):
    """Top-level guardrail policy.

    Attributes:
        version: Free-form policy version recorded in every audit line.
        fail_mode: ``closed`` blocks when the guardrail itself errors; ``open`` allows.
        actions: Default action per finding category.
        rule_overrides: Per-rule action overriding the category default (e.g. block private keys).
        max_scan_chars: Requests larger than this are handled according to ``fail_mode``.
    """

    version: str = "1"
    fail_mode: Literal["closed", "open"] = "closed"
    actions: dict[Category, Action] = {
        Category.INJECTION: Action.BLOCK,
        Category.SENSITIVE_MARKING: Action.ROUTE_LOCAL,
        Category.SECRET: Action.REDACT,
        Category.PII: Action.REDACT,
    }
    rule_overrides: dict[str, Action] = {}
    injection: InjectionPolicy = InjectionPolicy()
    routing: RoutingPolicy = RoutingPolicy()
    audit: AuditPolicy = AuditPolicy()
    max_scan_chars: int = Field(default=1_000_000, ge=1)

    @model_validator(mode="after")
    def _all_categories_covered(self) -> Policy:
        """Require an explicit action for every category so none is accidentally unset."""
        missing = [c.value for c in Category if c not in self.actions]
        if missing:
            raise ValueError(f"policy.actions is missing categories: {', '.join(missing)}")
        unknown = sorted(set(self.rule_overrides) - KNOWN_RULES)
        if unknown:
            raise ValueError(
                f"rule_overrides has unknown rule(s): {', '.join(unknown)}; "
                f"known rules: {', '.join(sorted(KNOWN_RULES))}"
            )
        for label, action in [
            ("actions.injection", self.actions[Category.INJECTION]),
            *[
                (f"rule_overrides.{r}", a)
                for r, a in self.rule_overrides.items()
                if r in _INJECTION_RULE_NAMES
            ],
        ]:
            if action is Action.REDACT:
                raise ValueError(f"{label}: injection findings cannot be redacted; use block")
        return self

    def action_for(self, category: Category, rule: str) -> Action:
        """Return the action for a finding, honouring per-rule overrides."""
        return self.rule_overrides.get(rule, self.actions[category])


def load_policy(path: str | Path) -> Policy:
    """Load and validate a policy YAML file.

    Args:
        path: Location of the YAML policy.

    Returns:
        The validated :class:`Policy`.

    Raises:
        ValueError: If the file is not a YAML mapping or fails validation (pydantic's
            ``ValidationError`` is a ``ValueError``). Code running inside the LiteLLM proxy
            must not let this propagate as ``ValueError``: LiteLLM treats that as "skip this
            guardrail and start anyway". See :class:`gateway.guardrails.GatewayGuardrail`.
        OSError: If the file cannot be read.
        yaml.YAMLError: If the file is not valid YAML.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level of the policy must be a mapping")
    return Policy.model_validate(raw)
