from rag.config import get_settings


def test_defaults_present(monkeypatch):
    monkeypatch.delenv("GROUNDEDNESS_THRESHOLD", raising=False)
    s = get_settings()
    assert s.gemini_model == "gemini-2.5-flash"
    assert s.groq_model == "llama-3.3-70b-versatile"
    assert s.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert s.groundedness_threshold == 0.7
    assert s.top_k == 4


def test_threshold_override(monkeypatch):
    monkeypatch.setenv("GROUNDEDNESS_THRESHOLD", "0.9")
    assert get_settings().groundedness_threshold == 0.9
