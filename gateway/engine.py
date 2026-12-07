"""Decision engine: findings + policy -> :class:`Decision`.

This module is pure (no I/O, no LiteLLM imports) so it can be unit-tested and evaluated
offline. The LiteLLM adapter in :mod:`gateway.guardrails` only translates between LiteLLM
request objects and this engine.
"""

from __future__ import annotations

import asyncio
import copy
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from gateway.detectors import Finding, injection_score, scan_text
from gateway.payload import Item, UnsupportedRequest, extract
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
        texts: The (possibly redacted) text of every scanned item, in item order.
        messages: Only for the message-list convenience API (:func:`evaluate`): the
            (possibly redacted) messages. A copy; the input is untouched.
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
    texts: tuple[str, ...] = ()
    messages: Sequence[Message] = ()
    error: str | None = None


#: At most this many grey-zone messages are sent to the LLM classifier per request (latest
#: first), bounding latency and cost.
MAX_CLASSIFIER_CALLS = 4


def injection_scope(items: Sequence[Item], policy: Policy) -> list[bool]:
    """Decide which items are scored by the injection heuristics.

    * ``user`` and ``tool`` items of the **current turn** (after the last assistant item) are
      scored. Earlier turns were scored when they were sent; chat UIs such as OpenWebUI resend
      the whole history on every call, so re-scoring it would make one blocked message poison
      every later turn.
    * ``assistant`` items are scored wherever they appear: a client-supplied assistant turn is
      attacker-controlled (forged history), not trusted model output.
    * ``system`` items are not scored unless ``injection.score_system_prompts`` is set,
      because operator prompts legitimately say "never reveal your system prompt".

    Args:
        items: Extracted items in conversation order.
        policy: The active policy.

    Returns:
        One flag per item.
    """
    last_assistant = max((i for i, it in enumerate(items) if it.role == "assistant"), default=-1)
    flags: list[bool] = []
    for i, item in enumerate(items):
        if item.role == "assistant":
            flags.append(True)
        elif item.role == "system":
            flags.append(policy.injection.score_system_prompts)
        else:
            flags.append(i > last_assistant)
    return flags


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


def _build(
    items: Sequence[Item],
    per_item: list[list[Finding]],
    policy: Policy,
    classifier_score: float | None = None,
) -> Decision:
    """Apply the policy to scanned findings and produce the final decision."""
    # Injection findings count per message, and only once that message's own score reaches
    # the threshold (so one old or unrelated message cannot add weight to another).
    top_score = 0
    effective: list[list[Finding]] = []
    for fs in per_item:
        score = injection_score(fs)
        top_score = max(top_score, score)
        effective.append(
            [
                f
                for f in fs
                if f.category is not Category.INJECTION or score >= policy.injection.threshold
            ]
        )

    texts: list[str] = []
    actions: set[Action] = {Action.ALLOW}
    cats: set[str] = set()
    counts: Counter[str] = Counter()
    redactions = 0
    for item, fs in zip(items, effective, strict=True):
        to_redact: list[Finding] = []
        for f in fs:
            action = policy.action_for(f.category, f.rule)
            counts[f.rule] += 1
            cats.add(f.category.value)
            actions.add(action)
            if action is Action.REDACT:
                to_redact.append(f)
        if to_redact:
            new_text, n = _redact_text(item.text, to_redact)
            texts.append(new_text)
            redactions += n
        else:
            texts.append(item.text)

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
        injection_score=top_score,
        classifier_score=classifier_score,
        texts=tuple(texts),
    )


def _scan(items: Sequence[Item], policy: Policy) -> list[list[Finding]]:
    """Run every detector over every item (CPU-bound; run in a worker thread when async)."""
    scope = injection_scope(items, policy)
    return [
        scan_text(item.text, include_injection=scoped)
        for item, scoped in zip(items, scope, strict=True)
    ]


def failure(items: Sequence[Item], policy: Policy, error: str) -> Decision:
    """Build the decision used when the guardrail cannot evaluate a request."""
    if policy.fail_mode == "closed":
        return Decision(action=Action.BLOCK, block=True, error=error)
    return Decision(action=Action.ALLOW, texts=tuple(i.text for i in items), error=error)


def _too_large(items: Sequence[Item], policy: Policy) -> bool:
    """Return True if the combined text exceeds ``policy.max_scan_chars``."""
    return sum(len(i.text) for i in items) > policy.max_scan_chars


def evaluate_items(items: Sequence[Item], policy: Policy) -> Decision:
    """Evaluate extracted items synchronously (heuristics only, no LLM classifier).

    Args:
        items: Scannable strings in conversation order (see :mod:`gateway.payload`).
        policy: The active policy.

    Returns:
        The :class:`Decision`. On internal error or oversize input the decision follows
        ``policy.fail_mode`` and ``error`` is set.
    """
    try:
        if _too_large(items, policy):
            return failure(items, policy, "input_exceeds_max_scan_chars")
        return _build(items, _scan(items, policy), policy)
    except Exception as exc:
        return failure(items, policy, type(exc).__name__)


async def evaluate_items_async(
    items: Sequence[Item],
    policy: Policy,
    classifier: InjectionClassifier | None = None,
) -> Decision:
    """Evaluate items without blocking the event loop, consulting the optional classifier.

    The regex scan runs in a worker thread. The classifier is consulted only for messages
    whose heuristic score is above zero but below the threshold (the grey zone), newest
    first and at most :data:`MAX_CLASSIFIER_CALLS` of them.

    Args:
        items: Scannable strings in conversation order.
        policy: The active policy.
        classifier: Async callable returning an injection probability, or ``None``.

    Returns:
        The :class:`Decision`. Classifier errors follow ``policy.fail_mode``.
    """
    try:
        if _too_large(items, policy):
            return failure(items, policy, "input_exceeds_max_scan_chars")
        per_item = await asyncio.to_thread(_scan, items, policy)
        cscore: float | None = None
        if classifier is not None and policy.injection.classifier.enabled:
            grey = [
                i
                for i, fs in enumerate(per_item)
                if 0 < injection_score(fs) < policy.injection.threshold
            ]
            for i in reversed(grey[-MAX_CLASSIFIER_CALLS:]):
                score = await classifier(items[i].text)
                cscore = score if cscore is None else max(cscore, score)
                if score >= policy.injection.classifier.threshold:
                    # Promote to a full-strength finding so the normal policy path applies.
                    promoted = Finding(
                        Category.INJECTION, "llm_classifier", 0, 0, policy.injection.threshold
                    )
                    per_item[i].append(promoted)
        return _build(items, per_item, policy, classifier_score=cscore)
    except Exception as exc:
        return failure(items, policy, type(exc).__name__)


def _with_messages(
    decision: Decision, body: dict[str, Any], apply: Callable[[Sequence[str]], None]
) -> Decision:
    """Attach the redacted ``messages`` to a decision from the message-list API."""
    if decision.block:
        return decision
    if decision.texts:
        apply(decision.texts)
    return replace(decision, messages=body["messages"])


def evaluate(messages: Sequence[Message], policy: Policy) -> Decision:
    """Evaluate an OpenAI-style message list synchronously (heuristics only).

    Convenience wrapper over :func:`evaluate_items` used by tests and the offline eval.

    Args:
        messages: Chat messages. They are never mutated.
        policy: The active policy.

    Returns:
        The :class:`Decision`, with redacted copies in ``messages``.
    """
    body: dict[str, Any] = {"messages": copy.deepcopy(list(messages))}
    try:
        ex = extract(body, "completion")
    except UnsupportedRequest as exc:
        return failure([], policy, exc.reason)
    return _with_messages(evaluate_items(ex.items, policy), body, ex.apply)


async def evaluate_async(
    messages: Sequence[Message],
    policy: Policy,
    classifier: InjectionClassifier | None = None,
) -> Decision:
    """Async variant of :func:`evaluate` that also consults the optional classifier."""
    body: dict[str, Any] = {"messages": copy.deepcopy(list(messages))}
    try:
        ex = extract(body, "acompletion")
    except UnsupportedRequest as exc:
        return failure([], policy, exc.reason)
    decision = await evaluate_items_async(ex.items, policy, classifier)
    return _with_messages(decision, body, ex.apply)
