"""Render the LiteLLM config, dropping models whose required env var is not set.

LiteLLM cannot conditionally include a ``model_list`` entry, so ``litellm/config.yaml`` tags
optional cloud models with ``model_info.requires_env``. At container start this script writes
a copy without entries whose variable is unset or empty, so the portal only lists models the
operator actually configured.

Usage: ``python -m gateway.render_config SRC DST``
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


def filter_models(config: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """Return a copy of ``config`` without models whose ``requires_env`` is unset/empty.

    Args:
        config: Parsed LiteLLM config.
        env: Environment mapping to consult (injectable for tests).

    Returns:
        A new config dict; the ``requires_env`` marker is removed from kept models.
    """
    kept: list[dict[str, Any]] = []
    for model in config.get("model_list", []):
        info = dict(model.get("model_info") or {})
        required = info.pop("requires_env", None)
        if required is not None and not env.get(str(required)):
            continue
        entry = {**model}
        if info:
            entry["model_info"] = info
        else:
            entry.pop("model_info", None)
        kept.append(entry)
    return {**config, "model_list": kept}


def main(argv: list[str]) -> int:
    """CLI entry point: render ``argv[1]`` to ``argv[2]``."""
    if len(argv) != 3:
        sys.stderr.write("usage: python -m gateway.render_config SRC DST\n")
        return 2
    src = yaml.safe_load(Path(argv[1]).read_text(encoding="utf-8"))
    rendered = filter_models(src, os.environ)
    Path(argv[2]).write_text(yaml.safe_dump(rendered, sort_keys=False), encoding="utf-8")
    names = [m["model_name"] for m in rendered["model_list"]]
    sys.stdout.write(f"rendered config with models: {', '.join(names)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
