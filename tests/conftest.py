"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from gateway.policy import Policy, load_policy

POLICY_FILE = Path(__file__).parent.parent / "gateway" / "policy.yaml"


@pytest.fixture
def policy() -> Policy:
    """The shipped default policy."""
    return load_policy(POLICY_FILE)


#: Notice-signing secret used by every test (also exported to the environment).
NOTICE_KEY = "test-notice-secret"


@pytest.fixture(autouse=True)
def notice_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin ``GATEWAY_NOTICE_SECRET`` so tests never depend on the developer's shell."""
    monkeypatch.setenv("GATEWAY_NOTICE_SECRET", NOTICE_KEY)
