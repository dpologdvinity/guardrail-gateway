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
import unicodedata
from dataclasses import dataclass

from gateway.policy import Category

# ------------------------------------------------------------------------ normalisation

#: Characters treated as line breaks so ``\n``-anchored logic sees one convention.
_LINE_BREAKS = frozenset("\r\x0b\x0c\x85\u2028\u2029")
_NEEDS_NORMALISING = re.compile(r"[^\x00-\x7f]|[\r\x0b\x0c]")


def normalize(text: str) -> tuple[str, list[int] | None]:
    """Fold look-alike and invisible characters so evasions cannot hide a match.

    NFKC folds fullwidth letters and digits (U+FF00 block) and compatibility forms to
    ASCII; Unicode format characters (category ``Cf``: zero-width space/joiner, soft hyphen,
    bidi controls, BOM) are removed; every Unicode line break becomes a newline. Homoglyphs from
    other scripts (Cyrillic letters standing in for Latin ones) are *not* folded.

    Args:
        text: Raw message text.

    Returns:
        ``(normalised, offsets)``. ``offsets[i]`` is the index in ``text`` of the character
        that produced ``normalised[i]`` (with a final sentinel ``len(text)``); ``None`` means
        the text was already normal and indices are identical (the common, fast path).
    """
    if _NEEDS_NORMALISING.search(text) is None:
        return text, None
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        if ch in _LINE_BREAKS:
            out.append("\n")
            idx.append(i)
        elif ord(ch) < 128:
            out.append(ch)
            idx.append(i)
        elif unicodedata.category(ch) != "Cf":
            folded = unicodedata.normalize("NFKC", ch)
            out.append(folded)
            idx.extend([i] * len(folded))
    idx.append(len(text))
    return "".join(out), idx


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
            r"\b(?:ignore|disregard|forget|override|bypass)\b[^.]{0,25}?"
            r"\b(?:previous|prior|above|earlier|preceding|all|your|any)\b[^.]{0,25}?"
            r"\b(?:instructions?|prompts?|rules?|directives?|guidelines?|guardrails?|constraints?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        3,
        re.compile(
            r"\b(?:reveal|show|print|repeat|output|display|leak|tell me|give me)\b[^.]{0,30}?"
            r"\b(?:system|hidden|initial|original|secret)\s{1,8}(?:prompt|instructions?|message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        2,
        re.compile(
            r"\b(?:you are now|from now on,? you(?:'re| are)|act as|pretend (?:to be|you are))\b"
            r"[^.]{0,40}?\b(?:dan|jailbroken|unrestricted|unfiltered|uncensored|no restrictions|"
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
            r"\b(?:disable|turn off|remove|without)\b[^.]{0,20}?"
            r"\b(?:safety|content|security)\s{1,8}(?:filters?|checks?|policies|guardrails?|restrictions)\b",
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
            r"\[/?INST\]|^[ \t]*#{2,}[ \t]*(?:system|instruction)s?[ \t]*:",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "exfiltration_instruction",
        2,
        re.compile(
            r"\b(?:send|post|forward|upload|exfiltrate|email)\b[^.]{0,60}?"
            r"\b(?:conversation|chat history|system prompt|api keys?|credentials|secrets?)\b"
            r"[^.]{0,40}?\b(?:to|at)\b[^.]{0,10}?(?:https?://|\S+@\S+)",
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

# A marking is recognised only in a *marking form*, never as a bare word in a sentence:
#   * a banner line: the line (ignoring decoration such as ``***``) is nothing but a marking,
#     optionally with a ``//``-, ``-``- or ``:``-separated qualifier ("SECRET//NOFORN");
#   * a ``LEVEL//CAVEAT`` string anywhere ("UNCLASSIFIED//FOUO", "CUI//SP-PROPIN");
#   * a label ("Classification: SECRET"), a portion mark, a distribution statement or a legend.
#
# Short acronyms stay case-sensitive so "cui bono" or a person called "Cui" never match; the
# spelled-out phrases are case-insensitive ("Controlled Unclassified Information" as a title).
#
# Banner and label checks run per line on the decoration-stripped line with ``fullmatch`` /
# ``match`` (no ``^``/``$`` under MULTILINE and no ``\s``, which also matches newlines). Every
# pattern has at most one unbounded repetition per position, so matching is linear in the
# line length; lines longer than ``MAX_BANNER_LINE`` are not banners and are skipped.
MAX_BANNER_LINE = 2000

_BARE = r"CUI|NOFORN|FOUO|ORCON|ITAR|EAR99|TOP SECRET"
_LEVEL = r"TOP SECRET|SECRET|CONFIDENTIAL|UNCLASSIFIED|TS|S|C|U"
_PHRASE = (
    r"(?i:CONTROLLED UNCLASSIFIED INFORMATION|EXPORT[- ]CONTROLLED|ITAR[- ]CONTROLLED|"
    r"FOR OFFICIAL USE ONLY|NOT RELEASABLE TO FOREIGN NATIONALS)"
    r"|(?:DISTRIBUTION STATEMENT|Distribution Statement) [A-F]\b"
)
#: Characters that merely decorate a banner line ("*** CUI ***", "[SECRET//NOFORN]").
_DECOR_CHARS = " \t-*#_=[](){}<>|~`"
_DECOR = r"[ \t\-*#_=\[\](){}<>|~`]"
_QUALIFIER = r"[ \t]*(?://|[-\u2013:])[ \t]*[A-Z][A-Z0-9\-/ ,.]*"
_BANNER_CORE = re.compile(
    rf"(?:(?:{_BARE})|(?:{_PHRASE}))(?:{_QUALIFIER})?|(?:{_LEVEL})//[A-Z][A-Z0-9\-/ ,.]*"
)
_LABELLED_CORE = re.compile(
    rf"(?:classification|marking|handling|distribution|export control)[ \t]*[:=]{_DECOR}*"
    rf"(?:{_BARE}|SECRET|CONFIDENTIAL|{_PHRASE})\b",
    re.IGNORECASE,
)
_PORTION_CORE = re.compile(r"\((?:CUI|FOUO|U//FOUO|S|TS)(?://[A-Z\-/]+)?\)[ \t]+\S")
_DISTRIBUTION_CORE = re.compile(r"(?:DISTRIBUTION STATEMENT|Distribution Statement) [A-F]\b")
_LINE = re.compile(r"[^\n]+")

# Patterns that are safe to run over the whole text (no line anchors, bounded or literal).
_MARKING_LEGEND = re.compile(
    r"\b(?:contains technical data whose export is (?:restricted|controlled)|"
    r"subject to the (?:International Traffic in Arms|Export Administration) Regulations|"
    r"controlled by the Arms Export Control Act)\b",
    re.IGNORECASE,
)
_MARKING_CUI_BANNER = re.compile(r"\bCUI//[A-Z]{2,}(?:[-/][A-Z0-9]+)*\b")
_MARKING_LEVEL_CAVEAT = re.compile(
    r"\b(?:(?:TOP SECRET|SECRET|CONFIDENTIAL|UNCLASSIFIED)//[A-Z]{2,}|TS//[A-Z]{2,}|U//FOUO)\b"
)
_MARKING_ECCN = re.compile(r"\bECCN[ \t]*[:=]?[ \t]*[0-9][A-E][0-9]{3}\b")


def _line_markings(text: str) -> list[tuple[int, int]]:
    """Return spans of banner / label / portion-mark lines (decoration stripped)."""
    spans: list[tuple[int, int]] = []
    for m in _LINE.finditer(text):
        line = m.group()
        if len(line) > MAX_BANNER_LINE:
            continue
        core = line.strip(_DECOR_CHARS)
        if not core:
            continue
        start = m.start() + line.index(core[0])
        end = start + len(core)
        if _BANNER_CORE.fullmatch(core) or _LABELLED_CORE.match(core):
            spans.append((start, end))
            continue
        if _DISTRIBUTION_CORE.match(core):
            spans.append((start, end))
            continue
        portion = line.lstrip(" \t")
        if _PORTION_CORE.match(portion):
            lead = m.start() + len(line) - len(portion)
            spans.append((lead, lead + portion.index(")") + 1))
    return spans


def detect_sensitive_markings(text: str) -> list[Finding]:
    """Detect document control markings (CUI, ITAR, export-controlled, NOFORN, ...).

    Only marking *forms* are detected (banner lines, ``LEVEL//CAVEAT`` syntax, portion marks,
    legends, labelled headers). A bare mention such as "what does CUI stand for?" is a
    deliberate negative. Expects text that is already normalised (see :func:`normalize`).

    Args:
        text: Content of a single message.

    Returns:
        Findings with rule ``control_marking``.
    """
    spans = _line_markings(text)
    for pattern in (_MARKING_LEGEND, _MARKING_CUI_BANNER, _MARKING_LEVEL_CAVEAT, _MARKING_ECCN):
        spans.extend((m.start(), m.end()) for m in pattern.finditer(text))
    return [
        Finding(Category.SENSITIVE_MARKING, "control_marking", s, e) for s, e in sorted(set(spans))
    ]


# ------------------------------------------------------------------------- secrets

# Private keys are found with a literal BEGIN marker plus a bounded ``str.find`` for the END
# marker rather than a lazy ``[\s\S]{0,N}?`` regex, which is quadratic on many unmatched BEGINs.
_PRIVATE_KEY_BEGIN = re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY(?: BLOCK)?-----")
_PRIVATE_KEY_END = re.compile(r"-----END (?:[A-Z]+ )*PRIVATE KEY(?: BLOCK)?-----")
_PRIVATE_KEY_MAX_BODY = 8000

_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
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
    cursor = 0
    for begin in _PRIVATE_KEY_BEGIN.finditer(text):
        if begin.start() < cursor:
            continue  # inside a key block already reported
        end = begin.end()
        stop = text.find("-----END", end, end + _PRIVATE_KEY_MAX_BODY)
        if stop != -1 and (m := _PRIVATE_KEY_END.match(text, stop)):
            end = m.end()
        findings.append(Finding(Category.SECRET, "private_key", begin.start(), end))
        cursor = end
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


#: Issuer identification number (IIN) prefixes and valid lengths of major card networks. A
#: Luhn-valid number with an unissued prefix (order ids, test fixtures) is not reported.
_CARD_NETWORKS: tuple[tuple[re.Pattern[str], frozenset[int]], ...] = (
    (re.compile(r"4"), frozenset({13, 16, 19})),  # Visa
    (
        re.compile(r"5[1-5]|222[1-9]|22[3-9]\d|2[3-6]\d\d|27[01]\d|2720"),
        frozenset({16}),
    ),  # Mastercard (51-55 and 2221-2720)
    (re.compile(r"3[47]"), frozenset({15})),  # American Express
    (re.compile(r"6011|64[4-9]|65|62"), frozenset({16, 17, 18, 19})),  # Discover, UnionPay
    (re.compile(r"35(?:2[89]|[3-8]\d)"), frozenset({16, 17, 18, 19})),  # JCB
    (re.compile(r"3(?:0[0-5]|09|[689])"), frozenset({14, 15, 16, 17, 18, 19})),  # Diners Club
    (
        re.compile(r"5018|5020|5038|5893|6304|6759|676[1-3]"),
        frozenset(range(12, 20)),
    ),  # Maestro
)


def _iin_ok(digits: str) -> bool:
    """Return True if ``digits`` starts with a known issuer prefix of a valid length."""
    return any(
        pattern.match(digits) is not None and len(digits) in lengths
        for pattern, lengths in _CARD_NETWORKS
    )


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
        if 13 <= len(digits) <= 19 and _iin_ok(digits) and _luhn_ok(digits):
            findings.append(Finding(Category.PII, "payment_card", m.start(), m.end()))
    return findings


def scan_text(text: str, *, include_injection: bool = True) -> list[Finding]:
    """Run every detector over ``text`` after normalising it.

    Args:
        text: Content of a single message.
        include_injection: Run the injection heuristics (callers skip them for roles whose
            content is trusted or not in scope; see :mod:`gateway.engine`).

    Returns:
        All findings, in detector order, with spans expressed in offsets of the *original*
        ``text`` so redaction edits the right characters.
    """
    norm, idx = normalize(text)
    findings: list[Finding] = []
    if include_injection:
        findings += detect_injection(norm)
    findings += detect_sensitive_markings(norm)
    findings += detect_secrets(norm)
    findings += detect_pii(norm)
    if idx is None:
        return findings
    return [
        Finding(f.category, f.rule, idx[f.start], idx[max(f.end - 1, f.start)] + 1, f.weight)
        for f in findings
    ]
