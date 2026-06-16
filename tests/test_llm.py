from rag.llm import ResilientLLM


class _Fail:
    def invoke(self, _):
        raise RuntimeError("rate limited")


class _Ok:
    def __init__(self, text):
        self._text = text

    def invoke(self, _):
        class M:  # mimic langchain message
            content = self._text
        return M()


def test_falls_back_to_secondary():
    llm = ResilientLLM(primary=_Fail(), secondary=_Ok("hi from groq"))
    assert llm.invoke("q") == "hi from groq"


def test_uses_primary_when_ok():
    llm = ResilientLLM(primary=_Ok("hi from gemini"), secondary=_Fail())
    assert llm.invoke("q") == "hi from gemini"
