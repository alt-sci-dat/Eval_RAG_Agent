import dataclasses
import time

import pytest
from fastapi.testclient import TestClient

from rag.api import ConfigError, create_app
from rag.config import get_settings

KEY = "test-key-123"
AUTH = {"X-API-Key": KEY}


class _FakeApp:
    def invoke(self, state):
        class _Doc:
            metadata = {"source": "auth.md"}

        return {
            "answer": "Access tokens expire after 60 minutes.",
            "confident": True,
            "groundedness": 0.9,
            "documents": [_Doc()],
        }


class _SlowApp:
    def invoke(self, state):
        time.sleep(0.5)
        return _FakeApp().invoke(state)


def _settings(**overrides):
    base = dataclasses.replace(
        get_settings(),
        api_keys=(KEY,),
        allow_anonymous=False,
        rate_limit_per_minute=0,
    )
    return dataclasses.replace(base, **overrides)


def _client(graph=None, **overrides):
    return TestClient(create_app(graph=graph or _FakeApp(), settings=_settings(**overrides)))


def test_health_needs_no_key():
    assert _client().get("/health").json() == {"status": "ok"}


def test_query_returns_answer_and_sources():
    r = _client().post("/query", json={"question": "When do tokens expire?"}, headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["confident"] is True
    assert "60 minutes" in body["answer"]
    assert body["sources"] == ["auth.md"]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_query_rejects_missing_or_wrong_key(headers):
    r = _client().post("/query", json={"question": "hi"}, headers=headers)
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "X-API-Key"


def test_any_configured_key_is_accepted():
    c = _client(api_keys=("a", "b"))
    assert c.post("/query", json={"question": "hi"}, headers={"X-API-Key": "b"}).status_code == 200


def test_anonymous_mode_allows_no_key():
    c = _client(api_keys=(), allow_anonymous=True)
    assert c.post("/query", json={"question": "hi"}).status_code == 200


def test_startup_fails_without_keys_unless_anonymous_allowed():
    app = create_app(graph=_FakeApp(), settings=_settings(api_keys=()))
    with pytest.raises(ConfigError):
        with TestClient(app):
            pass


def test_rate_limit_returns_429_with_retry_after():
    c = _client(rate_limit_per_minute=2)
    for _ in range(2):
        assert c.post("/query", json={"question": "hi"}, headers=AUTH).status_code == 200
    r = c.post("/query", json={"question": "hi"}, headers=AUTH)
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) >= 1


def test_rate_limit_is_per_key():
    c = _client(api_keys=("a", "b"), rate_limit_per_minute=1)
    assert c.post("/query", json={"question": "hi"}, headers={"X-API-Key": "a"}).status_code == 200
    assert c.post("/query", json={"question": "hi"}, headers={"X-API-Key": "a"}).status_code == 429
    assert c.post("/query", json={"question": "hi"}, headers={"X-API-Key": "b"}).status_code == 200


def test_invalid_key_does_not_consume_rate_limit():
    c = _client(rate_limit_per_minute=1)
    assert c.post("/query", json={"question": "hi"}, headers={"X-API-Key": "x"}).status_code == 401
    assert c.post("/query", json={"question": "hi"}, headers=AUTH).status_code == 200


@pytest.mark.parametrize("question", ["", "   "])
def test_blank_question_rejected(question):
    r = _client().post("/query", json={"question": question}, headers=AUTH)
    assert r.status_code == 422


def test_question_length_limit():
    c = _client(max_question_chars=10)
    assert c.post("/query", json={"question": "x" * 10}, headers=AUTH).status_code == 200
    r = c.post("/query", json={"question": "x" * 11}, headers=AUTH)
    assert r.status_code == 422
    assert "10 characters" in r.json()["detail"]


def test_body_size_limit_by_content_length():
    c = _client(max_request_bytes=100)
    r = c.post("/query", json={"question": "x" * 200}, headers=AUTH)
    assert r.status_code == 413


def test_body_size_limit_for_chunked_body():
    c = _client(max_request_bytes=100)

    def chunks():
        yield b'{"question": "'
        yield b"x" * 200
        yield b'"}'

    r = c.post(
        "/query",
        content=chunks(),
        headers={**AUTH, "Content-Type": "application/json"},
    )
    assert r.status_code == 413


def test_timeout_returns_504():
    c = _client(graph=_SlowApp(), request_timeout_s=0.05)
    r = c.post("/query", json={"question": "hi"}, headers=AUTH)
    assert r.status_code == 504
