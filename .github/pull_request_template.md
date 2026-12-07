## Summary

<!-- What changed and why. -->

## Checklist

- [ ] `ruff check`, `ruff format --check`, `mypy`, `pytest` pass locally
- [ ] Detector/policy change: new labelled case(s) added to `eval/cases.json`, including a negative
- [ ] `python -m eval.run_eval --check` passes; baseline only raised, never lowered
- [ ] Docs (README / ARCHITECTURE) updated if behaviour changed
- [ ] No secrets, absolute home paths, or personal data in the diff
