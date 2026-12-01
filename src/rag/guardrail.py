from __future__ import annotations

import re

NOT_CONFIDENT = "I'm not confident enough to answer this from the documents."

GRADE_PROMPT = """You are a strict grader. Given the CONTEXT and an ANSWER, rate how fully
the answer's claims are supported by the context. Reply with ONLY a number from 0 to 1,
where 1 means every claim is supported and 0 means unsupported.

CONTEXT:
{context}

ANSWER:
{answer}

Score:"""


def parse_score(text: str) -> float:
    # Accept 0, 1, 0.x, 1.0, and bare-decimal forms like ".85" that LLMs emit.
    match = re.search(r"(?<![\d.])(1(?:\.0+)?|0?\.\d+|[01])(?![\d])", text)
    if not match:
        return 0.0
    return max(0.0, min(1.0, float(match.group(1))))


def grade_with_raw(llm, answer: str, contexts: list[str]) -> tuple[float, str]:
    """Grade and also return the grader's raw reply (for eval diagnostics)."""
    prompt = GRADE_PROMPT.format(context="\n\n".join(contexts), answer=answer)
    raw = llm.invoke(prompt)
    return parse_score(raw), raw


def grade_groundedness(llm, answer: str, contexts: list[str]) -> float:
    return grade_with_raw(llm, answer, contexts)[0]


def apply(groundedness: float, threshold: float) -> tuple[bool, str | None]:
    if groundedness < threshold:
        return False, NOT_CONFIDENT
    return True, None
