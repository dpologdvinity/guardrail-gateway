"""Mint (or converge) the scoped LiteLLM virtual key that OpenWebUI uses.

OpenWebUI must not hold the LiteLLM master key: that key is an admin credential that can
change guardrail settings, create keys and read spend. This one-shot init step uses the
master key once, at stack start-up, to register a *virtual* key whose value comes from
``$OPENWEBUI_LITELLM_KEY`` with:

* ``key_type: llm_api``: it can call model routes only, not key/team/user management;
* an explicit model allow-list taken from the rendered LiteLLM config;
* metadata ``gateway_annotate: true`` (opts in to the signed response notice) and **no**
  ``disable_global_guardrails`` / ``opted_out_global_guardrails`` entries: only an admin can
  put those in key metadata, and the guardrail is ``default_on`` for every key.

The step is idempotent: if the key already exists it is updated to the same settings, so a
re-run also repairs a key that was edited by hand.

Environment: ``LITELLM_URL`` (default ``http://litellm:4000``), ``LITELLM_MASTER_KEY``,
``OPENWEBUI_LITELLM_KEY``, ``LITELLM_CONFIG`` (default ``/rendered/config.yaml``).
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

KEY_ALIAS = "open-webui"
Opener = Callable[[urllib.request.Request], Any]


def model_names(config_path: str | Path) -> list[str]:
    """Return the ``model_name`` of every entry in a LiteLLM config's ``model_list``."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    names = [str(m["model_name"]) for m in raw.get("model_list", []) if "model_name" in m]
    if not names:
        raise ValueError(f"{config_path}: model_list is empty; nothing to allow-list")
    return names


def key_settings(virtual_key: str, models: list[str]) -> dict[str, Any]:
    """Return the ``/key/generate`` body for the OpenWebUI key (see module docstring)."""
    if not virtual_key.startswith("sk-"):
        raise ValueError("OPENWEBUI_LITELLM_KEY must start with 'sk-'")
    return {
        "key": virtual_key,
        "key_alias": KEY_ALIAS,
        "key_type": "llm_api",
        "models": models,
        "metadata": {"gateway_annotate": True},
    }


def _post(opener: Opener, base_url: str, path: str, master_key: str, body: dict[str, Any]) -> int:
    """POST ``body`` as JSON with the master key; return the HTTP status (errors included)."""
    req = urllib.request.Request(  # noqa: S310 - operator-supplied http URL (compose network)
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {master_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener(req) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as err:
        return err.code


def mint(
    base_url: str,
    master_key: str,
    virtual_key: str,
    models: list[str],
    opener: Opener = urllib.request.urlopen,
) -> str:
    """Create the key, or update it to the same settings if it already exists.

    Returns:
        ``"created"`` or ``"updated"``.

    Raises:
        RuntimeError: If LiteLLM rejects both the create and the update.
    """
    body = key_settings(virtual_key, models)
    if _post(opener, base_url, "/key/generate", master_key, body) == 200:
        return "created"
    if _post(opener, base_url, "/key/update", master_key, body) == 200:
        return "updated"
    raise RuntimeError("LiteLLM rejected /key/generate and /key/update for the OpenWebUI key")


def main() -> int:
    """Entry point for ``python -m gateway.mint_key``."""
    try:
        outcome = mint(
            os.environ.get("LITELLM_URL", "http://litellm:4000"),
            os.environ["LITELLM_MASTER_KEY"],
            os.environ["OPENWEBUI_LITELLM_KEY"],
            model_names(os.environ.get("LITELLM_CONFIG", "/rendered/config.yaml")),
            opener=urllib.request.urlopen,  # looked up at call time so tests can patch it
        )
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        sys.stderr.write(f"key-init failed: {type(exc).__name__}: {exc}\n")
        return 1
    sys.stdout.write(f"key-init: OpenWebUI virtual key {outcome}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
