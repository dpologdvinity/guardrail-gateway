# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Security

- Policy load errors now stop the proxy (`RuntimeError`); previously a typo started it with no guardrail.
- OpenWebUI uses a scoped virtual key minted by a one-shot `key-init` step, not the master key.
- The hidden response notice is opt-in, anchored at the start of the reply and HMAC-signed.

### Fixed

- Quadratic regex behaviour on newline-heavy input; scanning moved off the event loop.
- Non-`messages` requests (Responses, completions, Anthropic, tool-call arguments) are now scanned; unknown call types fail closed.
- Injection scoring is per message; system prompts and old turns no longer block later turns; assistant turns are scored.
- Missed markings (`UNCLASSIFIED//FOUO`, `U//FOUO`, bare `TOP SECRET`, title case, fullwidth, zero-width evasions).

### Changed

- Unknown `rule_overrides` keys are rejected; local routing disables fallbacks; card detection checks issuer prefixes.
- The eval reports a held-out set separately with Wilson intervals and gates on cross-category false positives; `--live` defaults to the local alias.

### Added

- LiteLLM `CustomGuardrail` with policy-driven block, redact and force-local routing.
- Prompt-injection heuristics with an optional local LLM classifier for grey-zone scores.
- Detectors for document control markings, secrets and PII (demonstration, not certified).
- Structured JSON audit log that never contains request content.
- OpenWebUI Filter that shows a banner for redacted or locally routed requests.
- Labelled benchmark (68 cases), offline evaluator with a CI regression gate, optional live mode.
- Docker Compose stack: OpenWebUI, LiteLLM, PostgreSQL, Ollama with a tiny local model.
