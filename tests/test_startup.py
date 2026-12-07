"""A broken policy must stop the proxy, never start it without the guardrail.

LiteLLM's ``init_guardrails_v2`` catches ``ValueError``/``TypeError`` from a guardrail
constructor, logs "starting WITHOUT this guardrail" and carries on. pydantic's
``ValidationError`` is a ``ValueError``, so before the fix a typo in ``policy.yaml`` silently
produced a gateway with no guardrail. These tests drive the real LiteLLM initialiser in a
subprocess (it registers process-global callbacks).
"""

import subprocess
import sys
from pathlib import Path

import pytest

from gateway.guardrails import GatewayGuardrail

REPO = Path(__file__).parent.parent
POLICY = REPO / "gateway" / "policy.yaml"

_DRIVER = """
import os, sys
from litellm.proxy.guardrails.init_guardrails import init_guardrails_v2
import litellm
init_guardrails_v2(
    [{"guardrail_name": "gateway-guard", "litellm_params": {
        "guardrail": "gateway.guardrails.GatewayGuardrail",
        "mode": ["pre_call"], "default_on": True}}],
    config_file_path="litellm/config.yaml",
)
names = [type(c).__name__ for c in litellm.callbacks]
print("STARTED", names)
sys.exit(0 if "GatewayGuardrail" in names else 3)
"""


def run_proxy_init(policy: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argv, test-only
        [sys.executable, "-c", _DRIVER],
        cwd=REPO,
        env={"GATEWAY_POLICY": str(policy), "PATH": "/usr/bin:/bin", "HOME": str(REPO)},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def test_policy_typo_raises_runtime_error_not_value_error(tmp_path: Path) -> None:
    bad = tmp_path / "policy.yaml"
    bad.write_text(POLICY.read_text() + "actoins:\n  injection: block\n")
    with pytest.raises(RuntimeError) as exc:
        GatewayGuardrail(policy_path=str(bad), guardrail_name="g")
    assert not isinstance(exc.value, ValueError | TypeError)  # LiteLLM swallows those
    assert "Refusing to start" in str(exc.value)


@pytest.mark.parametrize(
    "content",
    [
        "fail_mode: sometimes\n",  # invalid enum value
        "- just\n- a list\n",  # wrong top-level type
        "{unterminated: [\n",  # YAML syntax error
    ],
)
def test_other_load_failures_are_also_fatal(tmp_path: Path, content: str) -> None:
    bad = tmp_path / "policy.yaml"
    bad.write_text(content)
    with pytest.raises(RuntimeError):
        GatewayGuardrail(policy_path=str(bad), guardrail_name="g")


def test_missing_policy_file_is_fatal(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        GatewayGuardrail(policy_path=str(tmp_path / "nope.yaml"), guardrail_name="g")


def test_annotate_without_secret_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GATEWAY_NOTICE_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="GATEWAY_NOTICE_SECRET"):
        GatewayGuardrail(annotate_responses=True, guardrail_name="g")


def test_real_litellm_initialiser_refuses_to_start_with_bad_policy(tmp_path: Path) -> None:
    bad = tmp_path / "policy.yaml"
    bad.write_text(POLICY.read_text() + "actoins:\n  injection: block\n")
    result = run_proxy_init(bad)
    assert result.returncode != 0
    assert "STARTED" not in result.stdout
    assert "RuntimeError" in result.stderr and "Refusing to start" in result.stderr


def test_real_litellm_initialiser_registers_guardrail_with_good_policy() -> None:
    result = run_proxy_init(POLICY)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "GatewayGuardrail" in result.stdout
