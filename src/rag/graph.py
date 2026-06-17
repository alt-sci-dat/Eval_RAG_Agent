from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from rag.guardrail import grade_groundedness, apply

ANSWER_PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
If the context does not contain the answer, say you don't know.

Context:
{context}

Question: {question}

Answer:"""


class AgentState(TypedDict, total=False):
    question: str
    documents: list[Document]
    answer: str
    groundedness: float
    confident: bool


def build_graph(vs, llm, settings):
    def retrieve(state: AgentState) -> AgentState:
        docs = vs.similarity_search(state["question"], k=settings.top_k)
        return {"documents": docs}

    def generate(state: AgentState) -> AgentState:
        context = "\n\n".join(d.page_content for d in state["documents"])
        prompt = ANSWER_PROMPT.format(context=context, question=state["question"])
        return {"answer": llm.invoke(prompt)}

    def grade(state: AgentState) -> AgentState:
        contexts = [d.page_content for d in state["documents"]]
        score = grade_groundedness(llm, state["answer"], contexts)
        confident, override = apply(score, settings.groundedness_threshold)
        result: AgentState = {"groundedness": score, "confident": confident}
        if override is not None:
            result["answer"] = override
        return result

    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("grade", grade)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "grade")
    g.add_edge("grade", END)
    return g.compile()
