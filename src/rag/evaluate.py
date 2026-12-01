from __future__ import annotations

import json
from pathlib import Path


def load_testset(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_eval_dataset(app, testset: list[dict]) -> dict:
    questions, answers, contexts, truths = [], [], [], []
    for row in testset:
        out = app.invoke({"question": row["question"]})
        questions.append(row["question"])
        answers.append(out["answer"])
        contexts.append([d.page_content for d in out["documents"]])
        truths.append(row["ground_truth"])
    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": truths,
    }


def run_ragas(dataset: dict, llm, embeddings) -> dict[str, float]:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    result = evaluate(
        Dataset.from_dict(dataset),
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings,
    )
    df = result.to_pandas()  # type: ignore[union-attr]  # evaluate() returns a result here
    return {
        "faithfulness": float(df["faithfulness"].mean()),
        "answer_relevancy": float(df["answer_relevancy"].mean()),
        "context_precision": float(df["context_precision"].mean()),
    }


def assert_thresholds(scores: dict[str, float], thresholds: dict[str, float]) -> list[str]:
    failures = []
    for metric, minimum in thresholds.items():
        value = scores.get(metric, 0.0)
        if value < minimum:
            failures.append(f"{metric}={value:.3f} below threshold {minimum}")
    return failures
