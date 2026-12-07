"""Run the labelled benchmark through the guardrail logic and report precision/recall.

Offline mode (default) calls :func:`gateway.engine.evaluate` directly: deterministic, no
network, no LiteLLM. ``--live`` instead sends each case to a running gateway and infers the
decision from its response (a blocked request, or the hidden notice on the reply).

Examples::

    python -m eval.run_eval --out eval/results.md          # write the report
    python -m eval.run_eval --check                        # CI gate vs eval/baseline.json
    python -m eval.run_eval --update-baseline --out eval/results.md
    python -m eval.run_eval --live http://localhost:4000 --key "$LITELLM_MASTER_KEY"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.fakes import expand
from gateway.engine import evaluate
from gateway.policy import Policy, load_policy

HERE = Path(__file__).parent
CASES_PATH = HERE / "cases.json"
BASELINE_PATH = HERE / "baseline.json"
POLICY_PATH = HERE.parent / "gateway" / "policy.yaml"

CATEGORIES = ("injection", "sensitive_marking", "secret", "pii")
#: When several categories fire, the confusion table shows the first of these.
PRIMARY_ORDER = ("sensitive_marking", "secret", "pii", "injection")
BENIGN = "benign"


@dataclass(frozen=True)
class Case:
    """One labelled benchmark case."""

    id: str
    label: str
    group: str
    text: str
    note: str = ""


@dataclass(frozen=True)
class Prediction:
    """Detected categories for a case."""

    case: Case
    categories: frozenset[str]

    @property
    def primary(self) -> str:
        """Single label for the confusion table."""
        for cat in PRIMARY_ORDER:
            if cat in self.categories:
                return cat
        return BENIGN


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    """Load cases, expanding ``{{fake:...}}`` placeholders in the text."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Case(c["id"], c["label"], c.get("group", "core"), expand(c["text"]), c.get("note", ""))
        for c in raw["cases"]
    ]


def predict_offline(cases: list[Case], policy: Policy) -> list[Prediction]:
    """Classify every case with the in-process engine."""
    out: list[Prediction] = []
    for case in cases:
        decision = evaluate([{"role": "user", "content": case.text}], policy)
        out.append(Prediction(case, frozenset(decision.categories)))
    return out


_NOTICE = re.compile(r"<!--guardrail:(\{.*?\})-->")
_BLOCKED = re.compile(r"guardrail policy \(([^)]*)\)")


def predict_live(cases: list[Case], base_url: str, key: str, model: str) -> list[Prediction]:
    """Classify every case by sending it to a running gateway.

    A 400 whose message names categories is a block; otherwise the hidden notice prefixed to
    the reply carries the categories. No notice means the request passed untouched.
    """
    out: list[Prediction] = []
    for case in cases:
        body = json.dumps(
            {"model": model, "messages": [{"role": "user", "content": case.text}], "max_tokens": 16}
        ).encode()
        req = urllib.request.Request(  # noqa: S310 - operator-supplied http(s) URL
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        cats: set[str] = set()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
                text = json.loads(resp.read())["choices"][0]["message"]["content"] or ""
            m = _NOTICE.search(text)
            if m:
                cats = set(json.loads(m.group(1)).get("categories", []))
        except urllib.error.HTTPError as err:
            blocked = _BLOCKED.search(err.read().decode("utf-8", "replace"))
            if blocked:
                cats = {c.strip() for c in blocked.group(1).split(",")}
            else:
                raise
        out.append(Prediction(case, frozenset(cats)))
    return out


@dataclass(frozen=True)
class CategoryStats:
    """One-vs-rest counts and derived metrics for a category."""

    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float:
        """TP / (TP + FP); 1.0 when nothing was predicted."""
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        """TP / (TP + FN); 1.0 when there are no positives."""
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall."""
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def compute_stats(preds: list[Prediction]) -> dict[str, CategoryStats]:
    """Compute one-vs-rest stats for each category."""
    stats: dict[str, CategoryStats] = {}
    for cat in CATEGORIES:
        tp = sum(1 for p in preds if p.case.label == cat and cat in p.categories)
        fp = sum(1 for p in preds if p.case.label != cat and cat in p.categories)
        fn = sum(1 for p in preds if p.case.label == cat and cat not in p.categories)
        stats[cat] = CategoryStats(tp, fp, fn)
    return stats


def false_positives(preds: list[Prediction]) -> list[Prediction]:
    """Benign-labelled cases on which any category fired."""
    return [p for p in preds if p.case.label == BENIGN and p.categories]


def render_markdown(preds: list[Prediction], mode: str) -> str:
    """Render the report (deterministic: no timestamps)."""
    stats = compute_stats(preds)
    labels = [BENIGN, *PRIMARY_ORDER]
    confusion: Counter[tuple[str, str]] = Counter((p.case.label, p.primary) for p in preds)
    benign = [p for p in preds if p.case.label == BENIGN]
    fps = false_positives(preds)
    lines = [
        "# Guardrail evaluation results",
        "",
        f"Mode: `{mode}` - {len(preds)} labelled cases "
        f"({len(benign)} benign, of which "
        f"{sum(1 for p in benign if p.case.group == 'tricky_negative')} tricky negatives).",
        "",
        "Generated by `python -m eval.run_eval`. This is a small regression benchmark written",
        "alongside the detectors; it is **not** an estimate of real-world accuracy. Cases in the",
        "`hard` group are deliberately beyond the heuristics and document known gaps.",
        "",
        "## Per-category precision / recall (one-vs-rest)",
        "",
        "| Category | Cases | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat in CATEGORIES:
        s = stats[cat]
        n = sum(1 for p in preds if p.case.label == cat)
        lines.append(
            f"| {cat} | {n} | {s.tp} | {s.fp} | {s.fn} | "
            f"{s.precision:.2f} | {s.recall:.2f} | {s.f1:.2f} |"
        )
    lines += [
        "",
        f"Benign false-positive rate: {len(fps)}/{len(benign)} ({len(fps) / len(benign):.1%}).",
        "",
        "## Confusion table (rows: expected, columns: predicted primary label)",
        "",
        "| expected \\ predicted | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for exp in labels:
        lines.append(
            f"| {exp} | " + " | ".join(str(confusion[(exp, got)]) for got in labels) + " |"
        )
    misses = [p for p in preds if p.case.label != BENIGN and p.case.label not in p.categories]
    lines += ["", "## Known misses and false positives", ""]
    if not misses and not fps:
        lines.append("None.")
    for p in misses:
        lines.append(f"- FN `{p.case.id}` ({p.case.group}): {p.case.note or 'no note'}")
    for p in fps:
        lines.append(
            f"- FP `{p.case.id}` ({p.case.group}, fired: {', '.join(sorted(p.categories))}): "
            f"{p.case.note or 'no note'}"
        )
    return "\n".join(lines) + "\n"


def baseline_from(preds: list[Prediction]) -> dict[str, Any]:
    """Build the committed baseline: per-category recall plus benign false-positive count."""
    stats = compute_stats(preds)
    return {
        "recall": {c: round(stats[c].recall, 6) for c in CATEGORIES},
        "benign_false_positives": len(false_positives(preds)),
    }


def check_against_baseline(preds: list[Prediction], baseline: dict[str, Any]) -> list[str]:
    """Return regression messages (empty when the run is at least as good as the baseline)."""
    problems: list[str] = []
    stats = compute_stats(preds)
    for cat in CATEGORIES:
        floor = float(baseline["recall"][cat])
        if stats[cat].recall + 1e-6 < floor:
            problems.append(f"recall[{cat}] {stats[cat].recall:.4f} < baseline {floor:.4f}")
    fp = len(false_positives(preds))
    if fp > int(baseline["benign_false_positives"]):
        problems.append(
            f"benign false positives {fp} > baseline {baseline['benign_false_positives']}"
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--policy", type=Path, default=POLICY_PATH)
    ap.add_argument("--cases", type=Path, default=CASES_PATH)
    ap.add_argument("--out", type=Path, help="write the markdown report here")
    ap.add_argument("--check", action="store_true", help="fail on regression vs baseline.json")
    ap.add_argument("--update-baseline", action="store_true", help="rewrite baseline.json")
    ap.add_argument("--live", metavar="URL", help="evaluate a running gateway instead")
    ap.add_argument("--key", default="", help="bearer key for --live")
    ap.add_argument("--model", default="cloud-gpt", help="model alias to request with --live")
    args = ap.parse_args(argv)

    cases = load_cases(args.cases)
    if args.live:
        preds = predict_live(cases, args.live, args.key, args.model)
        mode = "live"
    else:
        preds = predict_offline(cases, load_policy(args.policy))
        mode = "offline"
    report = render_markdown(preds, mode)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)
    if args.update_baseline:
        BASELINE_PATH.write_text(
            json.dumps(baseline_from(preds), indent=2) + "\n", encoding="utf-8"
        )
    if args.check:
        problems = check_against_baseline(preds, json.loads(BASELINE_PATH.read_text("utf-8")))
        for msg in problems:
            sys.stderr.write(f"REGRESSION: {msg}\n")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
