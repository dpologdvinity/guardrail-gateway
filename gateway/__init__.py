"""Guardrail gateway: policy-driven guardrails and safe routing for a LiteLLM proxy.

The package is split so the decision logic is importable without LiteLLM:

* :mod:`gateway.policy` - typed, validated policy model and YAML loader.
* :mod:`gateway.detectors` - prompt-injection heuristics and sensitive-data detectors.
* :mod:`gateway.engine` - turns detector findings plus a policy into a :class:`Decision`.
* :mod:`gateway.audit` - structured JSON audit lines that never contain raw content.
* :mod:`gateway.guardrails` - the LiteLLM ``CustomGuardrail`` adapter (needs LiteLLM).
"""

__version__ = "0.1.0"
