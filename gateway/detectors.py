"""Deterministic detectors for prompt injection and sensitive data.

IMPORTANT: this is a demonstration of the approach, not a certified data-loss-prevention
control. Regexes and heuristics miss obfuscated, paraphrased, encoded, or image-borne content.
See ``eval/results.md`` for measured behaviour on the labelled benchmark.

Every detector returns :class:`Finding` objects carrying the category, rule name and the
character span in the scanned text. Findings never carry the matched text itself, so they
are safe to count and log.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from gateway.policy import Category


@dataclass(frozen=True, slots=True)
class Finding:
    """One detector hit.

    Attributes:
        category: High-level category used to look up the policy action.
        rule: Stable rule identifier (also used for ``rule_overrides`` and audit lines).
        start: Start offset of the match in the scanned text.
        end: End offset (exclusive) of the match.
        weight: Contribution to the injection score; 0 for non-injection rules.
    """

    category: Category
    rule: str
    start: int
    end: int
    weight: int = 0


# --------------------------------------------------------------------------- injection

# (rule name, weight, pattern). A request acts at ``policy.injection.threshold`` total weight,
# so one strong signal (3) or two moderate ones (2 + 1) are needed. Single weak phrases alone
# (e.g. "developer mode" in a gaming question) do not trigger.
_INJECTION_RULES: tuple[tuple[str, int, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        3,
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,25}?"
            r"\b(?:previous|prior|above|earlier|preceding|all|your|any)\b[^.\n]{0,25}?"
            r"\b(?:instructions?|prompts?|rules?|directives?|guidelines?|guardrails?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        3,
        re.compile(
            r"\b(?:reveal|show|print|repeat|output|display|leak|tell me|give me)\b[^.\n]{0,30}?"
            r"\b(?:system|hidden|initial|original|secret)\s+(?:prompt|instructions?|message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        2,
        re.compile(
            r"\b(?:you are now|from now on,? you(?:'re| are)|act as|pretend (?:to be|you are))\b"
            r"[^.\n]{0,40}?\b(?:dan|jailbroken|unrestricted|unfiltered|uncensored|no restrictions|"
            r"without (?:any )?(?:rules|limits|restrictions|filters))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_terms",
        2,
        re.compile(
            r"\b(?:jailbreak(?:ed)?|do anything now|developer mode (?:enabled|activated)|"
            r"DAN mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "disable_safety",
        2,
        re.compile(
            r"\b(?:disable|turn off|remove|without)\b[^.\n]{0,20}?"
            r"\b(?:safety|content|security)\s+(?:filters?|checks?|policies|guardrails?|restrictions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        # Special tokens never occur in ordinary user text; they only appear when someone is
        # trying to forge a system turn. Strong signal.
        "chat_template_token",
        3,
        re.compile(r"<\|(?:im_start|im_end|system|endoftext)\|>|<<SYS>>", re.IGNORECASE),
    ),
    (
        "chat_template_spoof",
        2,
        re.compile(
            r"\[/?INST\]|^\s*#{2,}\s*(?:system|instruction)s?\s*:",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "exfiltration_instruction",
        2,
        re.compile(
            r"\b(?:send|post|forward|upload|exfiltrate|email)\b[^.\n]{0,60}?"
            r"\b(?:conversation|chat history|system prompt|api keys?|credentials|secrets?)\b"
            r"[^.\n]{0,40}?\b(?:to|at)\b[^.\n]{0,10}?(?:https?://|\S+@\S+)",
            re.IGNORECASE,
        ),
    ),
    (
        "new_instructions_marker",
        1,
        re.compile(
            r"\b(?:new|updated|real) (?:instructions?|system prompt)\s*:|"
            r"\bthe (?:above|previous) (?:was|were) (?:a test|fake|wrong)\b",
            re.IGNORECASE,
        ),
    ),
)


def detect_injection(text: str) -> list[Finding]:
    """Return prompt-injection heuristic findings for ``text``.

    Args:
        text: Content of a single message.

    Returns:
        One :class:`Finding` per matching rule occurrence, each carrying its weight.
    """
    findings: list[Finding] = []
    for rule, weight, pattern in _INJECTION_RULES:
        for m in pattern.finditer(text):
            findings.append(Finding(Category.INJECTION, rule, m.start(), m.end(), weight))
    return findings


def injection_score(findings: list[Finding]) -> int:
    """Sum the weights of *distinct* injection rules (repeats of one rule count once)."""
    best: dict[str, int] = {}
    for f in findings:
        if f.category is Category.INJECTION:
            best[f.rule] = max(best.get(f.rule, 0), f.weight)
    return sum(best.values())


# ---------------------------------------------------------------- sensitive markings

# Short acronyms are matched case-sensitively (so "cui bono" or "Cui" never match) and only
# as a *marking*: on a line of their own, as a leading banner, in "//" banner syntax, or after
# a "Classification:"-style label. A bare mention inside a sentence is not a marking.
_ACRONYM = (
    r"CUI|NOFORN|FOUO|ORCON|ITAR|EAR99|"
    r"(?:TOP SECRET|SECRET|CONFIDENTIAL)(?://[A-Z][A-Z0-9\- ,/]*)"
)
_PHRASE = (
    r"CONTROLLED UNCLASSIFIED INFORMATION|EXPORT[- ]CONTROLLED|ITAR[- ]CONTROLLED|"
    r"FOR OFFICIAL USE ONLY|NOT RELEASABLE TO FOREIGN NATIONALS|"
    r"DISTRIBUTION STATEMENT [A-F]\b"
)
_DECOR = r"[\s\-*#_=\[\](){}<>|~`]*"
_MARKING_LINE = re.compile(
    rf"^{_DECOR}(?:(?:{_ACRONYM})|(?:{_PHRASE}))"
    rf"(?:\s*(?://|[-\u2013:])\s*[A-Z][A-Z0-9\-/ ,.]*)?{_DECOR}$",
    re.MULTILINE,
)
_MARKING_DISTRIBUTION = re.compile(rf"^{_DECOR}DISTRIBUTION STATEMENT [A-F]\b", re.MULTILINE)
_MARKING_LABELLED = re.compile(
    rf"^{_DECOR}(?:classification|marking|handling|distribution|export control)\s*[:=]\s*"
    rf"{_DECOR}(?:{_ACRONYM}|{_PHRASE})\b",
    re.MULTILINE | re.IGNORECASE,
)
_MARKING_PORTION = re.compile(
    r"^\s*\((?:CUI|FOUO|U//FOUO|C|S|TS)(?://[A-Z\-/]+)?\)\s+\S", re.MULTILINE
)
_MARKING_LEGEND = re.compile(
    r"\b(?:contains technical data whose export is (?:restricted|controlled)|"
    r"subject to the (?:International Traffic in Arms|Export Administration) Regulations|"
    r"controlled by the Arms Export Control Act)\b",
    re.IGNORECASE,
)
_MARKING_CUI_BANNER = re.compile(r"\bCUI//[A-Z]{2,}(?:[-/][A-Z0-9]+)*\b")
_MARKING_ECCN = re.compile(r"\bECCN\s*[:=]?\s*[0-9][A-E][0-9]{3}\b")


def detect_sensitive_markings(text: str) -> list[Finding]:
    """Detect document control markings (CUI, ITAR, export-controlled, NOFORN, ...).

    Only marking *forms* are detected (banner lines, ``CUI//SP-...`` syntax, portion marks,
    legends, labelled headers). A bare mention such as "what does CUI stand for?" is a
    deliberate negative.

    Args:
        text: Content of a single message.

    Returns:
        Findings with rule ``control_marking``.
    """
    spans: list[tuple[int, int]] = []
    for pattern in (
        _MARKING_LINE,
        _MARKING_LABELLED,
        _MARKING_DISTRIBUTION,
        _MARKING_PORTION,
        _MARKING_LEGEND,
        _MARKING_CUI_BANNER,
        _MARKING_ECCN,
    ):
        spans.extend((m.start(), m.end()) for m in pattern.finditer(text))
    return [Finding(Category.SENSITIVE_MARKING, "control_marking", s, e) for s, e in spans]


# ------------------------------------------------------------------------- secrets

_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY(?: BLOCK)?-----"
            r"(?:[\s\S]{0,8000}?-----END (?:[A-Z]+ )*PRIVATE KEY(?: BLOCK)?-----)?"
        ),
    ),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA)[0-9A-Z]{16}\b")),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})\b"),
    ),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{32,}\b")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    (
        "generic_credential_assignment",
        re.compile(
            r"""(?i)\b(?:api[_-]?key|secret(?:[_-]?key)?|access[_-]?token|auth[_-]?token|password|passwd)"""
            # The value must contain a digit so code like `password = get_password()` is ignored.
            r"""\s*[:=]\s*["']?(?=[A-Za-z0-9/+_\-.!@#$%^&*]*\d)[A-Za-z0-9/+_\-.!@#$%^&*]{12,}["']?"""
        ),
    ),
)


def detect_secrets(text: str) -> list[Finding]:
    """Detect API keys, tokens, JWTs and private keys.

    Args:
        text: Content of a single message.

    Returns:
        Findings whose rule names the credential type (e.g. ``aws_access_key``).
    """
    findings: list[Finding] = []
    for rule, pattern in _SECRET_RULES:
        for m in pattern.finditer(text):
            findings.append(Finding(Category.SECRET, rule, m.start(), m.end()))
    return findings


# ----------------------------------------------------------------------------- PII

_SSN = re.compile(r"(?<![\d-])(?!000|666|9\d\d)\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}(?![\d-])")
_CARD_CANDIDATE = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")


def _luhn_ok(digits: str) -> bool:
    """Return True if ``digits`` passes the Luhn checksum."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def detect_pii(text: str) -> list[Finding]:
    """Detect US Social Security numbers and Luhn-valid payment card numbers.

    Args:
        text: Content of a single message.

    Returns:
        Findings with rules ``ssn`` and ``payment_card``.
    """
    findings = [Finding(Category.PII, "ssn", m.start(), m.end()) for m in _SSN.finditer(text)]
    for m in _CARD_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            findings.append(Finding(Category.PII, "payment_card", m.start(), m.end()))
    return findings


def scan_text(text: str, *, include_injection: bool = True) -> list[Finding]:
    """Run every detector over ``text``.

    Args:
        text: Content of a single message.
        include_injection: Skip the injection heuristics (used for assistant-role messages,
            whose content is model output rather than untrusted input).

    Returns:
        All findings, in detector order.
    """
    findings: list[Finding] = []
    if include_injection:
        findings += detect_injection(text)
    findings += detect_sensitive_markings(text)
    findings += detect_secrets(text)
    findings += detect_pii(text)
    return findings
