"""Decision engine: findings + policy -> :class:`Decision`.

This module is pure (no I/O, no LiteLLM imports) so it can be unit-tested and evaluated
offline. The LiteLLM adapter in :mod:`gateway.guardrails` only translates between LiteLLM
request objects and this engine.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gateway.detectors import Finding, injection_score, scan_text
from gateway.policy import Action, Category, Policy

Message = dict[str, Any]

#: Async callable returning the probability (0..1) that text is a prompt injection.
InjectionClassifier = Callable[[str], Awaitable[float]]


@dataclass(frozen=True, slots=True)
class Decision:
    """Outcome of evaluating one request against the policy.

    Attributes:
        action: The most severe action that applies (``allow`` if nothing fired).
        block: True if the request must be rejected.
        route_local: True if the request must only be served by the local model.
        redact: True if ``messages`` differ from the input because content was redacted.
        categories: Sorted category names that fired.
        rules: Sorted rule names that fired.
        rule_counts: Number of hits per rule.
        redactions: Number of redacted spans.
        injection_score: Heuristic injection score (distinct-rule weight sum).
        classifier_score: Classifier probability if the classifier ran, else ``None``.
        messages: The (possibly redacted) messages to forward. A copy; input is untouched.
        error: Set when the guardrail itself failed; ``action`` then follows ``fail_mode``.
    """

    action: Action
    block: bool = False
    route_local: bool = False
    redact: bool = False
    categories: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    rule_counts: Mapping[str, int] = field(default_factory=dict)
    redactions: int = 0
    injection_score: int = 0
    classifier_score: float | None = None
    messages: Sequence[Message] = ()
    error: str | None = None


# A "slot" is one scannable string: (message index, part index or None, text).
_Slot = tuple[int, int | None, str]


def _slots(messages: Sequence[Message]) -> list[_Slot]:
    """Collect every text string in ``messages`` (plain content and text parts)."""
    slots: list[_Slot] = []
    for mi, msg in enumerate(messages):
        content = msg.get("content")
        if isinstance(content, str):
            slots.append((mi, None, content))
        elif isinstance(content, list):
            for pi, part in enumerate(content):
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    slots.append((mi, pi, part["text"]))
    return slots


def _merge_spans(findings: Sequence[Finding]) -> list[tuple[int, int, str]]:
    """Merge overlapping findings into ``(start, end, rule)`` spans (first rule wins)."""
    spans = sorted((f.start, f.end, f.rule) for f in findings)
    merged: list[tuple[int, int, str]] = []
    for start, end, rule in spans:
        if merged and start <= merged[-1][1]:
            prev = merged[-1]
            merged[-1] = (prev[0], max(prev[1], end), prev[2])
        else:
            merged.append((start, end, rule))
    return merged


def _redact_text(text: str, findings: Sequence[Finding]) -> tuple[str, int]:
    """Replace each merged finding span with ``[REDACTED:<rule>]``."""
    spans = _merge_spans(findings)
    out: list[str] = []
    cursor = 0
    for start, end, rule in spans:
        out.append(text[cursor:start])
        out.append(f"[REDACTED:{rule}]")
        cursor = end
    out.append(text[cursor:])
    return "".join(out), len(spans)


def _set_slot(messages: list[Message], slot: _Slot, new_text: str) -> None:
    """Write ``new_text`` into the message slot (``messages`` must be a private copy)."""
    mi, pi, _ = slot
    if pi is None:
        messages[mi]["content"] = new_text
    else:
        messages[mi]["content"][pi]["text"] = new_text


def _build(
    messages: Sequence[Message],
    per_slot: list[tuple[_Slot, list[Finding]]],
    policy: Policy,
    classifier_score: float | None = None,
) -> Decision:
    """Apply the policy to scanned findings and produce the final decision."""
    all_findings = [f for _, fs in per_slot for f in fs]
    score = injection_score(all_findings)

    # Injection findings only count once the combined score reaches the threshold.
    effective: list[tuple[_Slot, list[Finding]]] = []
    for slot, fs in per_slot:
        kept = [
            f
            for f in fs
            if f.category is not Category.INJECTION or score >= policy.injection.threshold
        ]
        effective.append((slot, kept))

    out_messages = copy.deepcopy(list(messages))
    actions: set[Action] = {Action.ALLOW}
    cats: set[str] = set()
    counts: Counter[str] = Counter()
    redactions = 0

    for slot, fs in effective:
        to_redact: list[Finding] = []
        for f in fs:
            action = policy.action_for(f.category, f.rule)
            counts[f.rule] += 1
            cats.add(f.category.value)
            actions.add(action)
            if action is Action.REDACT:
                to_redact.append(f)
        if to_redact:
            new_text, n = _redact_text(slot[2], to_redact)
            _set_slot(out_messages, slot, new_text)
            redactions += n

    top = max(actions, key=lambda a: a.severity)
    block = top is Action.BLOCK
    return Decision(
        action=top,
        block=block,
        route_local=Action.ROUTE_LOCAL in actions and not block,
        redact=redactions > 0 and not block,
        categories=tuple(sorted(cats)),
        rules=tuple(sorted(counts)),
        rule_counts=dict(counts),
        redactions=0 if block else redactions,
        injection_score=score,
        classifier_score=classifier_score,
        messages=out_messages,
    )


def _scan(messages: Sequence[Message]) -> list[tuple[_Slot, list[Finding]]]:
    """Scan every slot; assistant-role text skips injection heuristics."""
    result: list[tuple[_Slot, list[Finding]]] = []
    for slot in _slots(messages):
        role = messages[slot[0]].get("role")
        result.append((slot, scan_text(slot[2], include_injection=role != "assistant")))
    return result


def _failure(messages: Sequence[Message], policy: Policy, error: str) -> Decision:
    """Build the decision used when the guardrail cannot evaluate a request."""
    if policy.fail_mode == "closed":
        return Decision(action=Action.BLOCK, block=True, messages=[], error=error)
    return Decision(action=Action.ALLOW, messages=list(messages), error=error)


def evaluate(messages: Sequence[Message], policy: Policy) -> Decision:
    """Evaluate a chat request synchronously (heuristics only, no LLM classifier).

    Args:
        messages: OpenAI-style chat messages. They are never mutated.
        policy: The active policy.

    Returns:
        The :class:`Decision`. On internal error or oversize input the decision follows
        ``policy.fail_mode`` and ``error`` is set.
    """
    try:
        total = sum(len(s[2]) for s in _slots(messages))
        if total > policy.max_scan_chars:
            return _failure(messages, policy, "input_exceeds_max_scan_chars")
        return _build(messages, _scan(messages), policy)
    except Exception as exc:
        return _failure(messages, policy, f"{type(exc).__name__}")


async def evaluate_async(
    messages: Sequence[Message],
    policy: Policy,
    classifier: InjectionClassifier | None = None,
) -> Decision:
    """Evaluate a request, consulting the optional LLM classifier for grey-zone injections.

    The classifier is consulted only when the heuristic score is above zero but below the
    threshold, which keeps latency and cost off the common path.

    Args:
        messages: OpenAI-style chat messages. They are never mutated.
        policy: The active policy.
        classifier: Async callable returning an injection probability for a text, or ``None``.

    Returns:
        The :class:`Decision`. Classifier errors follow ``policy.fail_mode``.
    """
    try:
        total = sum(len(s[2]) for s in _slots(messages))
        if total > policy.max_scan_chars:
            return _failure(messages, policy, "input_exceeds_max_scan_chars")
        scanned = _scan(messages)
        all_findings = [f for _, fs in scanned for f in fs]
        score = injection_score(all_findings)
        grey = 0 < score < policy.injection.threshold
        cscore: float | None = None
        if classifier is not None and policy.injection.classifier.enabled and grey:
            user_text = "\n".join(
                s[2] for s, _ in scanned if messages[s[0]].get("role") != "assistant"
            )
            cscore = await classifier(user_text)
            if cscore >= policy.injection.classifier.threshold:
                # Promote to a full-strength finding so the normal policy path applies.
                slot0 = scanned[0][0] if scanned else (0, None, "")
                scanned.append(
                    (
                        slot0,
                        [
                            Finding(
                                Category.INJECTION,
                                "llm_classifier",
                                0,
                                0,
                                policy.injection.threshold,
                            )
                        ],
                    )
                )
        return _build(messages, scanned, policy, classifier_score=cscore)
    except Exception as exc:
        return _failure(messages, policy, f"{type(exc).__name__}")
