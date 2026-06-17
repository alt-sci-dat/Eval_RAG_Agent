from fastapi.testclient import TestClient

from rag.api import create_app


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


def _client():
    return TestClient(create_app(graph=_FakeApp()))


def test_health():
    assert _client().get("/health").json() == {"status": "ok"}


def test_query_returns_answer_and_sources():
    r = _client().post("/query", json={"question": "When do tokens expire?"})
    body = r.json()
    assert body["confident"] is True
    assert "60 minutes" in body["answer"]
    assert body["sources"] == ["auth.md"]
