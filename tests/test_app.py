"""Offline API tests for app.py using FastAPI TestClient and dependency_overrides."""

from __future__ import annotations

import base64
from datetime import date
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from google.genai import types
import httpx
import pytest
from starlette.requests import Request

import app as app_module
from app import (
    RateLimiter,
    app,
    get_client_ip,
    get_github_client,
    get_rate_limiter,
    get_trusted_proxy_hops,
)
from github_client import GitHubClient


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _fake_github_client(*, private: bool = False) -> GitHubClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/acme/demo":
            return httpx.Response(
                200,
                json={
                    "name": "demo",
                    "owner": {"login": "acme"},
                    "private": private,
                    "default_branch": "main",
                    "description": "Demo repo",
                },
            )
        if request.url.path == "/repos/acme/demo/branches/main":
            return httpx.Response(200, json={"commit": {"sha": "abc123def"}})
        if request.url.path == "/repos/acme/demo/git/trees/abc123def":
            return httpx.Response(
                200,
                json={"tree": [{"path": "src/main.py", "type": "blob", "size": 30}], "truncated": False},
            )
        if request.url.path == "/repos/acme/demo/contents/src/main.py":
            content = "def hello():\n    return 42\n"
            return httpx.Response(
                200,
                json={
                    "type": "file",
                    "encoding": "base64",
                    "size": len(content),
                    "content": _b64(content),
                },
            )
        return httpx.Response(404)

    return GitHubClient(http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _make_tool_response(name: str, args: dict[str, Any]) -> Any:
    fc = types.FunctionCall(name=name, args=args)
    part = types.Part(function_call=fc)
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
        function_calls=[fc],
    )


class _FakeGenAI:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.models = self

    def generate_content(self, *, model: str, contents: list[Any], config: Any) -> Any:
        return self._responses.pop(0)


@pytest.fixture
def client_and_limiter(monkeypatch: pytest.MonkeyPatch):
    limiter = RateLimiter(per_ip_per_minute=10, daily_limit=100)
    app.dependency_overrides[get_github_client] = lambda: _fake_github_client()
    app.dependency_overrides[get_rate_limiter] = lambda: limiter
    app.dependency_overrides[get_trusted_proxy_hops] = lambda: 0

    fake_ai = _FakeGenAI(
        [
            _make_tool_response("read_files", {"paths": ["src/main.py"], "reason": "Read entry."}),
            _make_tool_response(
                "give_answer",
                {
                    "answer": "hello() returns 42.",
                    "citations": [
                        {
                            "path": "src/main.py",
                            "start_line": 2,
                            "end_line": 2,
                            "quote": "return 42",
                            "reason": "Return statement.",
                        },
                        {
                            "path": "src/main.py",
                            "start_line": 2,
                            "end_line": 2,
                            "quote": "return 999",
                            "reason": "Bad quote.",
                        },
                    ],
                    "confidence_status": "answered",
                    "missing_context": "",
                },
            ),
        ]
    )
    monkeypatch.setattr(app_module, "get_genai_client", lambda: fake_ai)

    try:
        with TestClient(app) as client:
            yield client, limiter
    finally:
        app.dependency_overrides.clear()


# --- Routes & security headers ---


def test_health_and_security_headers(client_and_limiter) -> None:
    client, _ = client_and_limiter
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "no-referrer"
    csp = res.headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "style-src 'self'" in csp
    assert "unsafe-inline" not in csp
    assert "access-control-allow-origin" not in res.headers


def test_serves_index_and_static_assets(client_and_limiter) -> None:
    client, _ = client_and_limiter
    index = client.get("/")
    assert index.status_code == 200
    assert "RepoLens" in index.text
    assert "/static/app.js" in index.text
    assert "/static/style.css" in index.text
    assert 'href="https://github.com/"' in index.text
    assert 'data-repo="https://github.com/rishisharma-07/repolens"' in index.text
    assert 'data-repo="https://github.com/pallets/itsdangerous"' not in index.text
    assert "data-question=" not in index.text
    assert "Real Failure Case" not in index.text
    assert "pallets/itsdangerous" not in index.text

    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


# --- /api/ask ---


def test_api_ask_happy_path_with_dropped_count(client_and_limiter) -> None:
    client, _ = client_and_limiter
    res = client.post(
        "/api/ask",
        json={"repo_url": "https://github.com/acme/demo", "question": "What does hello return?"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "answered"
    assert data["answer"] == "hello() returns 42."
    assert len(data["citations"]) == 1
    assert data["dropped_citations_count"] == 1
    assert data["files_read"][0]["path"] == "src/main.py"
    assert [d["action"] for d in data["decisions"]] == ["load_tree", "read_files", "give_answer"]


def test_api_ask_rejects_question_over_500_chars(client_and_limiter) -> None:
    client, _ = client_and_limiter
    res = client.post(
        "/api/ask",
        json={"repo_url": "acme/demo", "question": "a" * 501},
    )
    assert res.status_code == 422


def test_api_ask_rejects_private_repo(client_and_limiter) -> None:
    client, _ = client_and_limiter
    app.dependency_overrides[get_github_client] = lambda: _fake_github_client(private=True)
    res = client.post(
        "/api/ask",
        json={"repo_url": "acme/demo", "question": "What does it do?"},
    )
    assert res.status_code == 403
    assert "public" in res.json()["detail"].lower()


def test_api_ask_per_ip_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter = RateLimiter(per_ip_per_minute=2, daily_limit=100)
    app.dependency_overrides[get_github_client] = lambda: _fake_github_client()
    app.dependency_overrides[get_rate_limiter] = lambda: limiter
    app.dependency_overrides[get_trusted_proxy_hops] = lambda: 0

    def make_ai():
        return _FakeGenAI(
            [_make_tool_response("ask_clarification", {"question": "Which file?"})]
        )

    monkeypatch.setattr(app_module, "get_genai_client", make_ai)
    try:
        with TestClient(app) as client:
            for _ in range(2):
                assert (
                    client.post("/api/ask", json={"repo_url": "acme/demo", "question": "Hi?"}).status_code
                    == 200
                )
            blocked = client.post("/api/ask", json={"repo_url": "acme/demo", "question": "Hi?"})
            assert blocked.status_code == 429
            assert blocked.headers.get("retry-after") == "60"
    finally:
        app.dependency_overrides.clear()


def test_rate_limiter_daily_limit_and_reset() -> None:
    current_day = {"day": date(2026, 12, 29)}
    limiter = RateLimiter(
        per_ip_per_minute=10,
        daily_limit=2,
        clock=lambda: 100.0,
        utc_date_fn=lambda: current_day["day"],
    )
    limiter.check_and_record("1.1.1.1")
    limiter.check_and_record("2.2.2.2")
    with pytest.raises(app_module.HTTPException) as exc_info:
        limiter.check_and_record("3.3.3.3")
    assert exc_info.value.status_code == 429

    # Next UTC day resets the counter.
    current_day["day"] = date(2026, 12, 30)
    limiter.check_and_record("3.3.3.3")


def test_get_client_ip_respects_trusted_proxy_hops() -> None:
    def make_request(xff: str, peer: str = "10.0.0.1") -> Request:
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/ask",
            "headers": [(b"x-forwarded-for", xff.encode("latin-1"))] if xff else [],
            "client": (peer, 12345),
        }
        return Request(scope)

    # With 0 trusted hops, ignore spoofed X-Forwarded-For completely.
    assert get_client_ip(make_request("9.9.9.9"), 0) == "10.0.0.1"
    # With 1 trusted proxy hop (Render), take the rightmost entry (proxy-appended).
    assert get_client_ip(make_request("1.2.3.4, 203.0.113.5"), 1) == "203.0.113.5"
    # With missing header, fall back cleanly to peer IP.
    assert get_client_ip(make_request(""), 1) == "10.0.0.1"


def test_api_ask_hides_unexpected_error_details(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter = RateLimiter(per_ip_per_minute=10, daily_limit=100)
    app.dependency_overrides[get_github_client] = lambda: _fake_github_client()
    app.dependency_overrides[get_rate_limiter] = lambda: limiter
    app.dependency_overrides[get_trusted_proxy_hops] = lambda: 0

    def boom():
        raise RuntimeError("SECRET_API_KEY_LEAK")

    monkeypatch.setattr(app_module, "get_genai_client", boom)
    try:
        with TestClient(app) as client:
            res = client.post("/api/ask", json={"repo_url": "acme/demo", "question": "Hi?"})
            assert res.status_code == 500
            assert "SECRET_API_KEY_LEAK" not in res.text
            assert "Traceback" not in res.text
    finally:
        app.dependency_overrides.clear()
