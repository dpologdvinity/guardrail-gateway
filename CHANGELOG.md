# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- LiteLLM `CustomGuardrail` with policy-driven block, redact and force-local routing.
- Prompt-injection heuristics with an optional local LLM classifier for grey-zone scores.
- Detectors for document control markings, secrets and PII (demonstration, not certified).
- Structured JSON audit log that never contains request content.
- OpenWebUI Filter that shows a banner for redacted or locally routed requests.
- Labelled benchmark (68 cases), offline evaluator with a CI regression gate, optional live mode.
- Docker Compose stack: OpenWebUI, LiteLLM, PostgreSQL, Ollama with a tiny local model.
