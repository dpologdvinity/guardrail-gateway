"""Policy loading and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from gateway.detectors import _INJECTION_RULES
from gateway.policy import _INJECTION_RULE_NAMES, Action, Category, Policy, load_policy


def test_default_policy_file_is_valid(policy: Policy) -> None:
    assert policy.fail_mode == "closed"
    assert policy.actions[Category.SENSITIVE_MARKING] is Action.ROUTE_LOCAL
    assert policy.action_for(Category.SECRET, "private_key") is Action.BLOCK
    assert policy.action_for(Category.SECRET, "aws_access_key") is Action.REDACT


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text("fail_mod: open\n")
    with pytest.raises(ValidationError):
        load_policy(f)


def test_invalid_action_is_rejected(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text("actions: {injection: explode}\n")
    with pytest.raises(ValidationError):
        load_policy(f)


def test_missing_category_is_rejected() -> None:
    with pytest.raises(ValidationError, match="missing categories"):
        Policy(actions={Category.INJECTION: Action.BLOCK})


def test_injection_cannot_be_redacted() -> None:
    with pytest.raises(ValidationError, match="cannot be redacted"):
        Policy(
            actions={
                Category.INJECTION: Action.REDACT,
                Category.SENSITIVE_MARKING: Action.ROUTE_LOCAL,
                Category.SECRET: Action.REDACT,
                Category.PII: Action.REDACT,
            }
        )


def test_non_mapping_yaml_is_rejected(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="mapping"):
        load_policy(f)


def test_empty_file_yields_defaults(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text("")
    assert load_policy(f).fail_mode == "closed"


def test_severity_ordering() -> None:
    order = sorted(Action, key=lambda a: a.severity)
    assert order == [Action.ALLOW, Action.REDACT, Action.ROUTE_LOCAL, Action.BLOCK]


def test_injection_rule_names_in_sync_with_detectors() -> None:
    assert {r for r, _, _ in _INJECTION_RULES} | {"llm_classifier"} == set(_INJECTION_RULE_NAMES)
