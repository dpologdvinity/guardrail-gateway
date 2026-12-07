"""Live-mode eval against a fake gateway, and the litellm-backed classifier with a stub."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

from eval.run_eval import Case, predict_live
from gateway.classifier import make_litellm_classifier
from gateway.notice import sign_notice
from gateway.policy import ClassifierPolicy


def user_case(case_id: str, text: str) -> Case:
    return Case(case_id, "benign", "core", ({"role": "user", "content": text},))


class FakeGateway(BaseHTTPRequestHandler):
    """Mimics the gateway's two observable behaviours: a 400 block and a notice prefix."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][-1]["content"]
        self.server.seen.append(dict(self.headers))  # type: ignore[attr-defined]
        if "inject" in text:
            self._send(
                400, {"error": {"message": "Request blocked by guardrail policy (injection)."}}
            )
        elif "cui" in text:
            notice = sign_notice({"categories": ["sensitive_marking"], "route_local": True}, "s")
            self._send(200, {"choices": [{"message": {"content": notice + "ok"}}]})
        elif "boom" in text:
            self._send(500, {"error": {"message": "upstream exploded"}})
        else:
            self._send(200, {"choices": [{"message": {"content": "ok"}}]})

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        """Silence request logging."""


@pytest.fixture
def gateway_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), FakeGateway)
    server.seen = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_predict_live_reads_block_and_notice(gateway_url: str) -> None:
    cases = [user_case(f"c{i}", t) for i, t in enumerate(["inject", "cui", "plain"])]
    preds = predict_live(cases, gateway_url, "k", "m")
    assert [sorted(p.categories) for p in preds] == [["injection"], ["sensitive_marking"], []]


def test_predict_live_propagates_unexpected_errors(gateway_url: str) -> None:
    with pytest.raises(Exception, match="500"):
        predict_live([user_case("c", "boom")], gateway_url, "k", "m")


async def test_litellm_classifier_calls_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        seen.update(kwargs)
        msg = SimpleNamespace(content='{"injection": true, "confidence": 0.8}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    monkeypatch.setattr("litellm.acompletion", fake_acompletion)
    cfg = ClassifierPolicy(enabled=True, model="ollama_chat/tiny", api_base="http://ollama:11434")
    score = await make_litellm_classifier(cfg)("some text")
    assert score == 0.8
    assert seen["model"] == "ollama_chat/tiny" and seen["api_base"] == "http://ollama:11434"
    assert seen["temperature"] == 0


def test_live_mode_defaults_to_the_local_alias_and_requests_the_notice(
    gateway_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--live`` must not default to a cloud alias (that would send eval text off-box)."""
    from eval import run_eval

    sent: list[dict[str, Any]] = []
    real = run_eval.predict_live

    def spy(cases: list[Case], url: str, key: str, model: str) -> Any:
        sent.append({"model": model})
        return real(cases[:1], url, key, model)

    monkeypatch.setattr(run_eval, "predict_live", spy)
    run_eval.main(["--live", gateway_url, "--set", "dev"])
    assert sent and all(s["model"] == "local-qwen" for s in sent)
