"""The OpenWebUI filter installer talks to the documented functions API."""

import json
import urllib.error
import urllib.request
from typing import Any, cast

import pytest

from openwebui import install_filter


class FakeOpenWebUI:
    """Minimal stand-in for the OpenWebUI functions API."""

    def __init__(self, exists: bool = False, signin: int = 200) -> None:
        self.exists, self.signin = exists, signin
        self.active = self.is_global = False
        self.calls: list[tuple[str, str]] = []

    def __call__(self, req: urllib.request.Request, timeout: int = 0) -> "FakeOpenWebUI":
        self.path = req.full_url.split("3000", 1)[1]
        self.method = req.get_method()
        self.body = json.loads(cast(bytes, req.data)) if req.data else None
        self.calls.append((self.method, self.path))
        self.status, self.payload = self._route()
        if self.status != 200:
            raise urllib.error.HTTPError(req.full_url, self.status, "x", {}, None)  # type: ignore[arg-type]
        return self

    def _route(self) -> tuple[int, Any]:
        p = self.path
        if p.endswith("/signin"):
            return (200, {"token": "t"}) if self.signin == 200 else (self.signin, None)
        if p.endswith("/create"):
            return (400, None) if self.exists else (200, {"id": "sensitivity_banner"})
        if p.endswith("/update"):
            return 200, {}
        if p.endswith("/toggle/global"):
            self.is_global = not self.is_global
            return 200, {}
        if p.endswith("/toggle"):
            self.active = not self.active
            return 200, {}
        return 200, {"is_active": self.active, "is_global": self.is_global}

    def __enter__(self) -> "FakeOpenWebUI":
        return self

    def __exit__(self, *_a: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()


def run(fake: FakeOpenWebUI) -> None:
    install_filter.install("http://localhost:3000", "a@example.com", "pw", fake)


def test_creates_activates_and_globalises_the_filter() -> None:
    fake = FakeOpenWebUI()
    fake.status = 200
    run(fake)
    assert fake.active and fake.is_global
    assert ("POST", "/api/v1/functions/create") in fake.calls


def test_existing_function_is_updated_in_place() -> None:
    fake = FakeOpenWebUI(exists=True)
    run(fake)
    assert ("POST", "/api/v1/functions/id/sensitivity_banner/update") in fake.calls
    assert fake.active and fake.is_global


def test_sign_in_failure_is_reported() -> None:
    with pytest.raises(RuntimeError, match="sign-in"):
        run(FakeOpenWebUI(signin=401))


def test_main_requires_credentials(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OPENWEBUI_EMAIL", raising=False)
    assert install_filter.main() == 1
    assert "install_filter failed" in capsys.readouterr().err


def test_main_success(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeOpenWebUI()
    monkeypatch.setenv("OPENWEBUI_EMAIL", "a@example.com")
    monkeypatch.setenv("OPENWEBUI_PASSWORD", "pw")
    monkeypatch.setenv("OPENWEBUI_URL", "http://localhost:3000")
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert install_filter.main() == 0
    assert "installed" in capsys.readouterr().out
