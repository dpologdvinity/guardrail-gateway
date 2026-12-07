"""Audit sink wiring, config rendering and the eval harness gate."""

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from eval import run_eval
from gateway import audit
from gateway.engine import Decision
from gateway.policy import Action, load_policy
from gateway.render_config import filter_models, main


def test_build_audit_record_shape() -> None:
    d = Decision(
        action=Action.REDACT, redact=True, categories=("pii",), rule_counts={"ssn": 2}, redactions=2
    )
    rec = audit.build_audit_record(
        d,
        request_id="r",
        policy_version="v",
        requested_model="a",
        routed_model="a",
        user_id=None,
        message_count=3,
        input_chars=42,
        latency_ms=1.234,
        fail_mode="closed",
    )
    assert rec["rules"] == {"ssn": 2} and rec["latency_ms"] == 1.23
    assert json.loads(audit.emit(rec))["event"] == "guardrail_decision"


def test_configure_audit_logger_writes_file_and_is_idempotent(tmp_path: Path) -> None:
    logger = logging.getLogger(audit.AUDIT_LOGGER_NAME)
    saved = (list(logger.handlers), getattr(logger, "_gateway_configured", False))
    logger.handlers.clear()
    logger._gateway_configured = False  # type: ignore[attr-defined]
    try:
        f = tmp_path / "audit.jsonl"
        audit.configure_audit_logger(str(f))
        audit.configure_audit_logger(str(f))  # second call must not add handlers
        assert len(logger.handlers) == 2
        audit.emit({"event": "x"})
        for h in logger.handlers:
            h.flush()
        assert json.loads(f.read_text().strip()) == {"event": "x"}
    finally:
        for h in logger.handlers:
            h.close()
        logger.handlers[:] = saved[0]
        logger._gateway_configured = saved[1]  # type: ignore[attr-defined]


CONFIG: dict[str, Any] = {
    "model_list": [
        {"model_name": "local", "litellm_params": {"model": "ollama/x"}},
        {
            "model_name": "cloud",
            "litellm_params": {"model": "openai/y"},
            "model_info": {"requires_env": "OPENAI_API_KEY", "id": "keep"},
        },
        {
            "model_name": "other",
            "litellm_params": {"model": "z"},
            "model_info": {"requires_env": "OTHER_KEY"},
        },
    ],
    "general_settings": {"master_key": "m"},
}


def test_filter_models_keeps_only_configured() -> None:
    out = filter_models(CONFIG, {"OPENAI_API_KEY": "sk-x", "OTHER_KEY": ""})
    assert [m["model_name"] for m in out["model_list"]] == ["local", "cloud"]
    assert out["model_list"][1]["model_info"] == {"id": "keep"}  # marker removed
    assert out["general_settings"] == CONFIG["general_settings"]
    assert "requires_env" in CONFIG["model_list"][1]["model_info"]  # input untouched


def test_render_config_cli_with_shipped_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    dst = tmp_path / "out.yaml"
    src = Path(__file__).parent.parent / "litellm" / "config.yaml"
    assert main(["x", str(src), str(dst)]) == 0
    names = [m["model_name"] for m in __import__("yaml").safe_load(dst.read_text())["model_list"]]
    assert names == ["local-qwen", "cloud-claude"]
    assert main(["x"]) == 2


def test_shipped_config_references_existing_guardrail_and_local_alias() -> None:
    import yaml

    cfg = yaml.safe_load((Path(__file__).parent.parent / "litellm" / "config.yaml").read_text())
    policy = load_policy(Path(__file__).parent.parent / "gateway" / "policy.yaml")
    aliases = {m["model_name"] for m in cfg["model_list"]}
    assert policy.routing.local_model in aliases
    local = next(m for m in cfg["model_list"] if m["model_name"] == policy.routing.local_model)
    assert "model_info" not in local  # the local model must never be conditional
    assert (
        cfg["guardrails"][0]["litellm_params"]["guardrail"] == "gateway.guardrails.GatewayGuardrail"
    )
    assert cfg["guardrails"][0]["litellm_params"]["default_on"] is True


# ------------------------------------------------------------------ eval harness


def test_eval_cases_are_well_formed_and_expand() -> None:
    cases = run_eval.load_cases()
    assert len(cases) >= 60
    assert len({c.id for c in cases}) == len(cases)
    assert {c.label for c in cases} == {"benign", *run_eval.CATEGORIES}
    assert all("{{fake:" not in c.text for c in cases)


def test_eval_meets_committed_baseline() -> None:
    policy = load_policy(run_eval.POLICY_PATH)
    preds = run_eval.predict_offline(run_eval.load_cases(), policy)
    baseline = json.loads(run_eval.BASELINE_PATH.read_text())
    assert run_eval.check_against_baseline(preds, baseline) == []


def test_eval_gate_detects_regression() -> None:
    policy = load_policy(run_eval.POLICY_PATH)
    preds = run_eval.predict_offline(run_eval.load_cases(), policy)
    strict = run_eval.baseline_from(preds)
    strict["recall"]["pii"] = 1.0
    strict["benign_false_positives"] = 0
    problems = run_eval.check_against_baseline(preds, strict)
    assert any("recall[pii]" in p for p in problems)
    assert any("false positives" in p for p in problems)


def test_eval_cli_writes_report_and_checks(tmp_path: Path) -> None:
    out = tmp_path / "r.md"
    assert run_eval.main(["--out", str(out), "--check"]) == 0
    text = out.read_text()
    assert "Confusion table" in text and "| sensitive_marking |" in text


def test_stats_math() -> None:
    s = run_eval.CategoryStats(tp=3, fp=1, fn=1)
    assert s.precision == 0.75 and s.recall == 0.75 and s.f1 == 0.75
    assert run_eval.CategoryStats(0, 0, 0).precision == 1.0
