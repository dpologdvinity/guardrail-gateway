# Security policy

## Scope and status

Guardrail Gateway is a portfolio/demonstration project. Its sensitive-data detection is a
demonstration of the technique and is **not** a certified or audited control. Do not rely on
it as your only protection for regulated data.

## Reporting a vulnerability

Please report suspected vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/dpologdvinity/guardrail-gateway/security/advisories/new)
rather than a public issue. Include a description, reproduction steps and the affected commit.
You can expect an acknowledgement within a few days. Detector bypasses (inputs that evade a
documented rule) are welcome as normal issues or pull requests with a new benchmark case.

## Handling secrets

* `.env` is gitignored; only `.env.example` with placeholders is committed.
* The test and benchmark suites assemble fake credentials at runtime (`eval/fakes.py`), so
  no secret-shaped literals live in the repository. CI runs gitleaks to keep it that way.
* Audit logs record decisions, never request content.
