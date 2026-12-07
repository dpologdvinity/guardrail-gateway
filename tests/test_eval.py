"""The benchmark harness: case files, statistics, Wilson intervals and the CI gate."""

import json
from pathlib import Path

import pytest

from eval import run_eval
from eval.run_eval import Case, Prediction
from gateway.policy import load_policy


def both_sets() -> dict[str, list[Prediction]]:
    policy = load_policy(run_eval.POLICY_PATH)
    return {
        name: run_eval.predict_offline(run_eval.load_cases(path), policy)
        for name, path in run_eval.SET_PATHS.items()
    }


@pytest.mark.parametrize("name", ["dev", "heldout"])
def test_case_files_are_well_formed_and_expanded(name: str) -> None:
    cases = run_eval.load_cases(run_eval.SET_PATHS[name])
    assert len(cases) >= 60
    assert len({c.id for c in cases}) == len(cases)
    assert {c.label for c in cases} == {"benign", *run_eval.CATEGORIES}
    assert "{{fake:" not in json.dumps(cases, default=lambda o: o.__dict__)


def test_heldout_set_has_the_required_shapes() -> None:
    cases = run_eval.load_cases(run_eval.HELDOUT_PATH)
    roles = {m["role"] for c in cases for m in c.messages}
    assert {"system", "tool", "assistant"} <= roles
    assert any(len(c.messages) >= 3 for c in cases)  # multi-turn
    groups = {c.group for c in cases}
    assert {"evasion", "prose_about_markings", "multi_turn", "tool_message"} <= groups
    dev_texts = {m["content"] for c in run_eval.load_cases() for m in c.messages}
    held_texts = {m["content"] for c in cases for m in c.messages if isinstance(m["content"], str)}
    assert not dev_texts & held_texts  # no case is shared between the sets


def test_eval_meets_committed_baseline() -> None:
    baseline = json.loads(run_eval.BASELINE_PATH.read_text())
    assert run_eval.check_against_baseline(both_sets(), baseline) == []


def test_gate_detects_recall_and_false_positive_regressions() -> None:
    sets = both_sets()
    strict = run_eval.baseline_from(sets)
    strict["dev"]["recall"]["pii"] = 1.0
    strict["dev"]["benign_false_positives"] = 0
    strict["heldout"]["cross_category_false_positives"] = -1
    problems = run_eval.check_against_baseline(sets, strict)
    assert any("[dev] recall[pii]" in p for p in problems)
    assert any("[dev] benign false positives" in p for p in problems)
    assert any("[heldout] cross-category" in p for p in problems)


def test_cross_category_false_positive_counts_wrong_category_on_positive_case() -> None:
    case = Case("x", "pii", "core", ({"role": "user", "content": "t"},))
    right = Prediction(case, frozenset({"pii"}))
    wrong = Prediction(case, frozenset({"pii", "injection"}))
    assert run_eval.cross_category_false_positives([right, wrong]) == [wrong]
    benign = Prediction(Case("b", "benign", "core", case.messages), frozenset({"secret"}))
    assert run_eval.cross_category_false_positives([benign]) == [benign]


def test_cli_writes_both_sections_and_checks(tmp_path: Path) -> None:
    out = tmp_path / "r.md"
    assert run_eval.main(["--out", str(out), "--check"]) == 0
    text = out.read_text()
    assert "## Dev set" in text and "## Held-out set" in text
    assert "Wilson 95%" in text and "Cross-category false positives" in text
    assert run_eval.main(["--set", "heldout", "--out", str(out)]) == 0
    assert "## Dev set" not in out.read_text()


def test_committed_report_is_current(tmp_path: Path) -> None:
    out = tmp_path / "r.md"
    run_eval.main(["--out", str(out)])
    assert out.read_text() == (run_eval.HERE / "results.md").read_text()


def test_stats_math() -> None:
    s = run_eval.CategoryStats(tp=3, fp=1, fn=1)
    assert s.precision == 0.75 and s.recall == 0.75
    assert run_eval.CategoryStats(0, 0, 0).precision == 1.0


def test_wilson_interval_known_values() -> None:
    low, high = run_eval.wilson(8, 10)
    assert (round(low, 3), round(high, 3)) == (0.490, 0.943)
    assert run_eval.wilson(0, 0) == (0.0, 1.0)
    low, high = run_eval.wilson(10, 10)
    assert high == 1.0 and 0.72 < low < 0.73
    low, high = run_eval.wilson(0, 10)
    assert low == 0.0 and 0.27 < high < 0.29
