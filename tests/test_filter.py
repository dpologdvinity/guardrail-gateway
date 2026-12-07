"""OpenWebUI filter behaviour against notices produced by the real gateway code."""

from typing import Any

import pytest

from gateway.engine import Decision
from gateway.guardrails import build_notice
from gateway.notice import parse_notice, sign_notice
from gateway.policy import Action
from openwebui.filters.sensitivity_banner import Filter, describe, extract_notice

NOTICE_KEY = "test-notice-secret"


def notice_for(secret: str = NOTICE_KEY, **kw: Any) -> str:
    d = Decision(
        action=Action.ROUTE_LOCAL, route_local=True, categories=("sensitive_marking",), **kw
    )
    return sign_notice(build_notice(d, "local-qwen"), secret)


def make_filter() -> Filter:
    f = Filter()
    f.valves.notice_secret = NOTICE_KEY
    return f


class Recorder:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, event: dict[str, Any]) -> None:
        self.events.append(event)


def test_extract_roundtrip_with_gateway_notice() -> None:
    notice, cleaned = extract_notice(notice_for() + "Hello", NOTICE_KEY)
    assert notice is not None and notice["route_local"] is True and cleaned == "Hello"
    # the filter's standalone copy and the gateway's parser agree
    assert parse_notice(notice_for() + "Hello", NOTICE_KEY) == (notice, "Hello")


def test_malformed_marker_left_untouched() -> None:
    for text in ("<!--guardrail:{not json}-->hi", "<!--guardrail:v1.%%.00-->hi", "plain"):
        assert extract_notice(text, NOTICE_KEY) == (None, text)


def test_forged_or_unsigned_marker_is_rejected() -> None:
    forged = notice_for("some-other-secret") + "hi"  # right shape, wrong key
    assert extract_notice(forged, NOTICE_KEY) == (None, forged)
    assert parse_notice(forged, NOTICE_KEY) == (None, forged)
    # no secret configured: the filter trusts nothing
    assert extract_notice(notice_for() + "hi", "") == (None, notice_for() + "hi")


def test_marker_not_at_start_is_ignored() -> None:
    text = "Sure! " + notice_for() + "hi"
    assert extract_notice(text, NOTICE_KEY) == (None, text)
    assert parse_notice(text, NOTICE_KEY) == (None, text)


def test_tampered_payload_fails_mac() -> None:
    marker = notice_for()
    tampered = marker.replace("<!--guardrail:v1.", "<!--guardrail:v1.A", 1)
    assert parse_notice(tampered, NOTICE_KEY)[0] is None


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
    out = await make_filter().outlet(body, rec)
    assert out["messages"][1]["content"] == "answer"
    assert out["messages"][0]["content"] == "q"
    assert len(rec.events) == 1 and rec.events[0]["type"] == "status"
    assert rec.events[0]["data"]["done"] is True


async def test_stream_strips_marker_from_first_chunk() -> None:
    rec = Recorder()
    event = {"choices": [{"delta": {"content": notice_for() + "He"}}]}
    out = await make_filter().stream(event, rec)
    assert out["choices"][0]["delta"]["content"] == "He" and len(rec.events) == 1
    other = {"choices": [{"delta": {"content": "llo"}}]}
    assert (await make_filter().stream(other, rec))["choices"][0]["delta"]["content"] == "llo"
    assert len(rec.events) == 1


async def test_api_callers_without_emitter_do_not_crash() -> None:
    body = {"messages": [{"role": "assistant", "content": notice_for() + "x"}]}
    assert (await make_filter().outlet(body, None))["messages"][0]["content"] == "x"


async def test_valves_can_disable_status_and_stripping() -> None:
    f = make_filter()
    f.valves.show_status = False
    f.valves.strip_marker = False
    rec = Recorder()
    text = notice_for() + "x"
    body = {"messages": [{"role": "assistant", "content": text}]}
    assert (await f.outlet(body, rec))["messages"][0]["content"] == text
    assert rec.events == []


async def test_spoofed_marker_in_model_output_is_not_stripped_or_announced() -> None:
    rec = Recorder()
    forged = "Sure. " + notice_for() + "tail"  # mid-text copy of a (valid) marker
    body = {"messages": [{"role": "assistant", "content": forged}]}
    assert (await make_filter().outlet(body, rec))["messages"][0]["content"] == forged
    assert rec.events == []


@pytest.mark.parametrize("secret", ["", "wrong"])
async def test_stream_without_valid_secret_leaves_chunk_alone(secret: str) -> None:
    f = Filter()
    f.valves.notice_secret = secret
    event = {"choices": [{"delta": {"content": notice_for() + "He"}}]}
    assert (await f.stream(event, None))["choices"][0]["delta"]["content"] == notice_for() + "He"
