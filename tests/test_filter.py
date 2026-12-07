"""OpenWebUI filter behaviour against notices produced by the real gateway code."""

from typing import Any

from gateway.engine import Decision
from gateway.guardrails import build_notice
from gateway.policy import Action
from openwebui.filters.sensitivity_banner import Filter, describe, extract_notice


def notice_for(**kw: Any) -> str:
    d = Decision(
        action=Action.ROUTE_LOCAL, route_local=True, categories=("sensitive_marking",), **kw
    )
    return build_notice(d, "local-qwen")


class Recorder:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, event: dict[str, Any]) -> None:
        self.events.append(event)


def test_extract_roundtrip_with_gateway_notice() -> None:
    notice, cleaned = extract_notice(notice_for() + "Hello")
    assert notice is not None and notice["route_local"] is True and cleaned == "Hello"


def test_malformed_marker_left_untouched() -> None:
    text = "<!--guardrail:{not json}-->hi"
    assert extract_notice(text) == (None, text)
    assert extract_notice("<!--guardrail:[1]-->hi") == (None, "<!--guardrail:[1]-->hi")
    assert extract_notice("plain") == (None, "plain")


def test_describe_variants() -> None:
    assert "local model" in describe({"route_local": True, "categories": ["sensitive_marking"]})
    assert "2 value(s) redacted" in describe({"redactions": 2, "categories": ["pii"]})
    assert "policy applied" in describe({})


async def test_outlet_strips_marker_and_emits_status() -> None:
    rec = Recorder()
    body = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": notice_for() + "answer"},
        ]
    }
    out = await Filter().outlet(body, rec)
    assert out["messages"][1]["content"] == "answer"
    assert out["messages"][0]["content"] == "q"
    assert len(rec.events) == 1 and rec.events[0]["type"] == "status"
    assert rec.events[0]["data"]["done"] is True


async def test_stream_strips_marker_from_first_chunk() -> None:
    rec = Recorder()
    event = {"choices": [{"delta": {"content": notice_for() + "He"}}]}
    out = await Filter().stream(event, rec)
    assert out["choices"][0]["delta"]["content"] == "He" and len(rec.events) == 1
    other = {"choices": [{"delta": {"content": "llo"}}]}
    assert (await Filter().stream(other, rec))["choices"][0]["delta"]["content"] == "llo"
    assert len(rec.events) == 1


async def test_api_callers_without_emitter_do_not_crash() -> None:
    body = {"messages": [{"role": "assistant", "content": notice_for() + "x"}]}
    assert (await Filter().outlet(body, None))["messages"][0]["content"] == "x"


async def test_valves_can_disable_status_and_stripping() -> None:
    f = Filter()
    f.valves.show_status = False
    f.valves.strip_marker = False
    rec = Recorder()
    text = notice_for() + "x"
    body = {"messages": [{"role": "assistant", "content": text}]}
    assert (await f.outlet(body, rec))["messages"][0]["content"] == text
    assert rec.events == []
