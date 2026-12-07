# Contributing

## Setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"      # installs litellm[proxy]==1.112.2 for typing and the real base class
```

## Checks (all run in CI)

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy                    # strict
.venv/bin/pytest --cov=gateway --cov=eval --cov=openwebui
.venv/bin/python -m eval.run_eval --check        # fails if recall drops below eval/baseline.json
docker compose --env-file .env.example config -q
```

## Changing detectors or policy

1. Add a labelled case to `eval/cases.json` first (the dev set; it informs the rules).
   `eval/heldout.json` is the separate held-out set: add to it when you find a new failure
   mode, but do not tune detectors against it case by case, or it stops being held out.
   Both sets accept `text` (one user message) or a full `messages` conversation.
   Use `{{fake:name}}` placeholders from `eval/fakes.py` for credentials and PII; never commit
   secret-shaped literals.
2. Change the detector or policy.
3. Regenerate the report and, only if recall or false positives genuinely improved, the baseline:
   `python -m eval.run_eval --out eval/results.md --update-baseline`.
   Never lower the baseline to make CI pass; fix the regression instead.
4. Add unit tests, including at least one negative (a benign input that must not fire).

## Workflow

* Default branch is `master`; open pull requests from a topic branch.
* Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `test:`,
  `docs:`, `chore:`, `ci:`, `refactor:`) with small, atomic commits.
* Every module needs docstrings; keep `mypy --strict` and `ruff` clean without suppressions.
* Do not write absolute home paths or any secret into files, commits or logs.
