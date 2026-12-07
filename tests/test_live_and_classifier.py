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
from gateway.policy import ClassifierPolicy


class FakeGateway(BaseHTTPRequestHandler):
    """Mimics the gateway's two observable behaviours: a 400 block and a notice prefix."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][0]["content"]
        if "inject" in text:
            self._send(
                400, {"error": {"message": "Request blocked by guardrail policy (injection)."}}
            )
        elif "cui" in text:
            notice = '<!--guardrail:{"categories":["sensitive_marking"],"route_local":true}-->\n'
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
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_predict_live_reads_block_and_notice(gateway_url: str) -> None:
    cases = [Case(f"c{i}", "benign", "core", t) for i, t in enumerate(["inject", "cui", "plain"])]
    preds = predict_live(cases, gateway_url, "k", "m")
    assert [sorted(p.categories) for p in preds] == [["injection"], ["sensitive_marking"], []]


def test_predict_live_propagates_unexpected_errors(gateway_url: str) -> None:
    with pytest.raises(Exception, match="500"):
        predict_live([Case("c", "benign", "core", "boom")], gateway_url, "k", "m")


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
