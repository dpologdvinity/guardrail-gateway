"""Run the labelled benchmarks through the guardrail logic and report precision/recall.

Two case sets are evaluated and reported **separately**:

* ``cases.json`` (the *dev* set) was written alongside the detectors and informed the rules;
  it is a regression suite, not an accuracy estimate.
* ``heldout.json`` was written separately (multi-turn chats, system prompts, tool messages,
  evasions, benign prose that mentions markings) and the rules were not tuned to it, apart
  from the explicitly listed evasion fixes; see README "Evaluation".

Offline mode (default) calls :func:`gateway.engine.evaluate` directly: deterministic, no
network, no LiteLLM. ``--live`` instead sends each case to a running gateway and infers the
decision from its response (a blocked request, or the signed notice on the reply).

Intervals are Wilson 95% score intervals; with tens of cases they are wide, which is the point.

Examples::

    python -m eval.run_eval --out eval/results.md          # write the report
    python -m eval.run_eval --check                        # CI gate vs eval/baseline.json
    python -m eval.run_eval --update-baseline --out eval/results.md
    python -m eval.run_eval --live http://localhost:4000 --key "$OPENWEBUI_LITELLM_KEY" --set dev
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.fakes import expand_obj
from gateway.engine import evaluate
from gateway.notice import parse_notice
from gateway.policy import Policy, load_policy

HERE = Path(__file__).parent
CASES_PATH = HERE / "cases.json"
HELDOUT_PATH = HERE / "heldout.json"
SET_PATHS = {"dev": CASES_PATH, "heldout": HELDOUT_PATH}
BASELINE_PATH = HERE / "baseline.json"
POLICY_PATH = HERE.parent / "gateway" / "policy.yaml"

CATEGORIES = ("injection", "sensitive_marking", "secret", "pii")
#: When several categories fire, the confusion table shows the first of these.
PRIMARY_ORDER = ("sensitive_marking", "secret", "pii", "injection")
BENIGN = "benign"


Message = dict[str, Any]


@dataclass(frozen=True)
class Case:
    """One labelled benchmark case: a conversation and the category it should trigger."""

    id: str
    label: str
    group: str
    messages: tuple[Message, ...]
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

    @property
    def cross_category(self) -> frozenset[str]:
        """Categories that fired although they are not the case label (all of them if benign)."""
        return self.categories - {self.case.label}


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    """Load cases, expanding ``{{fake:...}}`` placeholders.

    A case has either ``text`` (one user message) or ``messages`` (a full conversation).
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases: list[Case] = []
    for c in raw["cases"]:
        messages = c.get("messages") or [{"role": "user", "content": c["text"]}]
        cases.append(
            Case(
                c["id"],
                c["label"],
                c.get("group", "core"),
                tuple(expand_obj(messages)),
                c.get("note", ""),
            )
        )
    return cases


def predict_offline(cases: list[Case], policy: Policy) -> list[Prediction]:
    """Classify every case with the in-process engine."""
    return [
        Prediction(case, frozenset(evaluate(list(case.messages), policy).categories))
        for case in cases
    ]


_BLOCKED = re.compile(r"guardrail policy \(([^)]*)\)")


def predict_live(cases: list[Case], base_url: str, key: str, model: str) -> list[Prediction]:
    """Classify every case by sending it to a running gateway.

    A 400 whose message names categories is a block; otherwise the signed notice at the start
    of the reply (requested with ``x-guardrail-notice: 1``) carries the categories. No notice
    means the request passed untouched. The notice is decoded without verifying its MAC (this
    tool does not know the secret).
    """
    out: list[Prediction] = []
    for case in cases:
        body = json.dumps(
            {"model": model, "messages": list(case.messages), "max_tokens": 16}
        ).encode()
        req = urllib.request.Request(  # noqa: S310 - operator-supplied http(s) URL
            f"{base_url.rstrip('/')}/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "x-guardrail-notice": "1",
            },
        )
        cats: set[str] = set()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
                text = json.loads(resp.read())["choices"][0]["message"]["content"] or ""
            notice, _ = parse_notice(text, None)
            if notice:
                cats = set(notice.get("categories", []))
        except urllib.error.HTTPError as err:
            blocked = _BLOCKED.search(err.read().decode("utf-8", "replace"))
            if blocked:
                cats = {c.strip() for c in blocked.group(1).split(",")}
            else:
                raise
        out.append(Prediction(case, frozenset(cats)))
    return out


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default).

    Args:
        successes: Number of successes.
        total: Number of trials.
        z: Normal quantile (1.96 for 95%).

    Returns:
        ``(low, high)``; ``(0.0, 1.0)`` when ``total`` is zero (no information).
    """
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _fmt(successes: int, total: int) -> str:
    """Format ``k/n`` as ``0.83 [0.55, 0.95]`` (or ``n/a`` for an empty denominator)."""
    if total == 0:
        return "n/a"
    low, high = wilson(successes, total)
    return f"{successes / total:.2f} [{low:.2f}, {high:.2f}]"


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


def cross_category_false_positives(preds: list[Prediction]) -> list[Prediction]:
    """Cases where a category fired that is not the case's label (benign cases included)."""
    return [p for p in preds if p.cross_category]


def render_set(title: str, blurb: str, preds: list[Prediction]) -> list[str]:
    """Render the report section for one case set."""
    stats = compute_stats(preds)
    labels = [BENIGN, *PRIMARY_ORDER]
    confusion: Counter[tuple[str, str]] = Counter((p.case.label, p.primary) for p in preds)
    benign = [p for p in preds if p.case.label == BENIGN]
    fps = false_positives(preds)
    cross = cross_category_false_positives(preds)
    lines = [
        f"## {title}",
        "",
        f"{len(preds)} labelled cases ({len(benign)} benign). {blurb}",
        "",
        "Precision and recall with Wilson 95% intervals in brackets.",
        "",
        "| Category | Cases | TP | FP | FN | Precision [95% CI] | Recall [95% CI] |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for cat in CATEGORIES:
        s = stats[cat]
        n = sum(1 for p in preds if p.case.label == cat)
        lines.append(
            f"| {cat} | {n} | {s.tp} | {s.fp} | {s.fn} | "
            f"{_fmt(s.tp, s.tp + s.fp)} | {_fmt(s.tp, s.tp + s.fn)} |"
        )
    lines += [
        "",
        f"- Benign false-positive rate: {len(fps)}/{len(benign)} = {_fmt(len(fps), len(benign))}",
        f"- Cross-category false positives (a category fired that is not the label, benign "
        f"cases included): {len(cross)}/{len(preds)} cases",
        "",
        "Confusion table (rows: expected, columns: predicted primary label):",
        "",
        "| expected \\ predicted | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for exp in labels:
        lines.append(
            f"| {exp} | " + " | ".join(str(confusion[(exp, got)]) for got in labels) + " |"
        )
    misses = [p for p in preds if p.case.label != BENIGN and p.case.label not in p.categories]
    lines += ["", "Known misses and false positives:", ""]
    if not misses and not cross:
        lines.append("None.")
    for p in misses:
        lines.append(f"- FN `{p.case.id}` ({p.case.group}): {p.case.note or 'no note'}")
    for p in cross:
        lines.append(
            f"- FP `{p.case.id}` ({p.case.group}, label {p.case.label}, fired: "
            f"{', '.join(sorted(p.cross_category))}): {p.case.note or 'no note'}"
        )
    return lines


def render_markdown(sets: dict[str, list[Prediction]], mode: str) -> str:
    """Render the full report (deterministic: no timestamps)."""
    lines = [
        "# Guardrail evaluation results",
        "",
        f"Mode: `{mode}`. Generated by `python -m eval.run_eval`.",
        "",
        "Read this with care. The **dev set** was written alongside the detectors and",
        "informed the rules, so its numbers are optimistic and serve as a regression suite.",
        "The **held-out set** was written separately and not used to tune the rules (except",
        "for the evasion fixes listed in the README); it is the less biased number, but with",
        "this few cases the intervals are wide. Neither is an estimate of real-world accuracy.",
        "Cases in the `hard` group are deliberately beyond the heuristics.",
        "",
    ]
    if "dev" in sets:
        lines += render_set(
            "Dev set (`eval/cases.json`)",
            "Informed the rules; regression use only.",
            sets["dev"],
        )
        lines.append("")
    if "heldout" in sets:
        lines += render_set(
            "Held-out set (`eval/heldout.json`)",
            "Multi-turn chats, system prompts, tool messages, evasions, benign prose.",
            sets["heldout"],
        )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def baseline_from(sets: dict[str, list[Prediction]]) -> dict[str, Any]:
    """Build the committed baseline: per set, recall floors and false-positive ceilings."""
    out: dict[str, Any] = {}
    for name, preds in sets.items():
        stats = compute_stats(preds)
        out[name] = {
            "recall": {c: round(stats[c].recall, 6) for c in CATEGORIES},
            "benign_false_positives": len(false_positives(preds)),
            "cross_category_false_positives": len(cross_category_false_positives(preds)),
        }
    return out


def check_against_baseline(
    sets: dict[str, list[Prediction]], baseline: dict[str, Any]
) -> list[str]:
    """Return regression messages (empty when every set is at least as good as its baseline)."""
    problems: list[str] = []
    for name, preds in sets.items():
        base = baseline[name]
        stats = compute_stats(preds)
        for cat in CATEGORIES:
            floor = float(base["recall"][cat])
            if stats[cat].recall + 1e-6 < floor:
                problems.append(
                    f"[{name}] recall[{cat}] {stats[cat].recall:.4f} < baseline {floor:.4f}"
                )
        fp = len(false_positives(preds))
        if fp > int(base["benign_false_positives"]):
            problems.append(
                f"[{name}] benign false positives {fp} > baseline {base['benign_false_positives']}"
            )
        cross = len(cross_category_false_positives(preds))
        if cross > int(base["cross_category_false_positives"]):
            problems.append(
                f"[{name}] cross-category false positives {cross} > baseline "
                f"{base['cross_category_false_positives']}"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--policy", type=Path, default=POLICY_PATH)
    ap.add_argument("--set", choices=["dev", "heldout", "both"], default="both")
    ap.add_argument("--out", type=Path, help="write the markdown report here")
    ap.add_argument("--check", action="store_true", help="fail on regression vs baseline.json")
    ap.add_argument("--update-baseline", action="store_true", help="rewrite baseline.json")
    ap.add_argument("--live", metavar="URL", help="evaluate a running gateway instead")
    ap.add_argument("--key", default="", help="bearer key for --live")
    ap.add_argument(
        "--model", default="local-qwen", help="model alias to request with --live (local default)"
    )
    args = ap.parse_args(argv)

    names = ["dev", "heldout"] if args.set == "both" else [args.set]
    policy = None if args.live else load_policy(args.policy)
    sets: dict[str, list[Prediction]] = {}
    for name in names:
        cases = load_cases(SET_PATHS[name])
        if args.live:
            sets[name] = predict_live(cases, args.live, args.key, args.model)
        else:
            assert policy is not None
            sets[name] = predict_offline(cases, policy)
    report = render_markdown(sets, "live" if args.live else "offline")
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        sys.stdout.write(report)
    if args.update_baseline:
        BASELINE_PATH.write_text(json.dumps(baseline_from(sets), indent=2) + "\n", encoding="utf-8")
    if args.check:
        problems = check_against_baseline(sets, json.loads(BASELINE_PATH.read_text("utf-8")))
        for msg in problems:
            sys.stderr.write(f"REGRESSION: {msg}\n")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
