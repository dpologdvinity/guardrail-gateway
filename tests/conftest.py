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
