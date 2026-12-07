"""The OpenWebUI virtual-key init step: scoped, idempotent, never admin-capable."""

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from gateway import mint_key

KEY = "sk-test-openwebui"


class FakeResponse:
    def __init__(self, status: int) -> None:
        self.status = status

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_a: object) -> None:
        return None


class FakeLiteLLM:
    """Records requests; ``generate`` is the status returned for /key/generate."""

    def __init__(self, generate: int = 200, update: int = 200) -> None:
        self.status = {"/key/generate": generate, "/key/update": update}
        self.calls: list[tuple[str, dict[str, Any], str]] = []

    def __call__(self, req: urllib.request.Request) -> FakeResponse:
        path = req.full_url.removeprefix("http://litellm:4000")
        self.calls.append((path, json.loads(req.data or b"{}"), req.get_header("Authorization")))  # type: ignore[arg-type]
        status = self.status[path]
        if status != 200:
            raise urllib.error.HTTPError(req.full_url, status, "err", {}, None)  # type: ignore[arg-type]
        return FakeResponse(status)


def test_key_is_llm_api_only_with_explicit_models_and_no_guardrail_opt_outs() -> None:
    body = mint_key.key_settings(KEY, ["local-qwen", "cloud-gpt"])
    assert body["key_type"] == "llm_api" and body["key"] == KEY
    assert body["models"] == ["local-qwen", "cloud-gpt"]  # explicit allow-list, never "all"
    assert body["metadata"] == {"gateway_annotate": True}
    flat = json.dumps(body)
    assert "disable_global_guardrails" not in flat and "opted_out_global_guardrails" not in flat
    assert "master" not in flat.lower()


def test_virtual_key_must_look_like_a_litellm_key() -> None:
    with pytest.raises(ValueError, match="sk-"):
        mint_key.key_settings("plain", ["m"])


def test_mint_creates_with_the_master_key_as_bearer() -> None:
    fake = FakeLiteLLM()
    assert mint_key.mint("http://litellm:4000", "master", KEY, ["m"], fake) == "created"
    assert [c[0] for c in fake.calls] == ["/key/generate"]
    assert fake.calls[0][2] == "Bearer master"


def test_mint_updates_an_existing_key_so_reruns_repair_drift() -> None:
    fake = FakeLiteLLM(generate=400)
    assert mint_key.mint("http://litellm:4000", "master", KEY, ["m"], fake) == "updated"
    assert [c[0] for c in fake.calls] == ["/key/generate", "/key/update"]
    assert fake.calls[1][1] == fake.calls[0][1]  # identical settings


def test_mint_fails_loudly_when_litellm_rejects_both() -> None:
    with pytest.raises(RuntimeError):
        mint_key.mint("http://litellm:4000", "master", KEY, ["m"], FakeLiteLLM(400, 500))


def test_model_names_come_from_the_rendered_config(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("model_list:\n  - model_name: a\n  - model_name: b\n")
    assert mint_key.model_names(cfg) == ["a", "b"]
    cfg.write_text("model_list: []\n")
    with pytest.raises(ValueError, match="empty"):
        mint_key.model_names(cfg)


def test_main_reports_failure_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for var in ("LITELLM_MASTER_KEY", "OPENWEBUI_LITELLM_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert mint_key.main() == 1
    assert "key-init failed" in capsys.readouterr().err


def test_main_success(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("model_list:\n  - model_name: a\n")
    monkeypatch.setenv("LITELLM_MASTER_KEY", "master")
    monkeypatch.setenv("OPENWEBUI_LITELLM_KEY", KEY)
    monkeypatch.setenv("LITELLM_CONFIG", str(cfg))
    monkeypatch.setenv("LITELLM_URL", "http://litellm:4000")
    fake = FakeLiteLLM()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert mint_key.main() == 0
    assert "created" in capsys.readouterr().out


def test_compose_gives_openwebui_the_virtual_key_not_the_master_key() -> None:
    import yaml

    compose = yaml.safe_load((Path(__file__).parent.parent / "docker-compose.yml").read_text())
    owui = compose["services"]["open-webui"]
    assert "OPENWEBUI_LITELLM_KEY" in owui["environment"]["OPENAI_API_KEY"]
    assert "MASTER" not in json.dumps(owui["environment"])
    assert owui["environment"]["ENABLE_FORWARD_USER_INFO_HEADERS"] == "true"
    assert owui["depends_on"]["key-init"]["condition"] == "service_completed_successfully"
    assert "MASTER" not in json.dumps(compose["services"]["key-init"]["entrypoint"])
