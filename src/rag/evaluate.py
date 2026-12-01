"""Evaluation harness: test-set loading, behaviour checks, RAGAS scoring, thresholds.

The test set (``eval/testset.json``) has three categories:

* ``answerable``   - the corpus contains the answer. Scored with RAGAS and with a
  deterministic check that the agent answered (did not refuse) and mentioned the
  key facts listed in ``must_contain``.
* ``unanswerable`` - plausible questions the corpus does not answer. The agent
  must refuse / say it does not know.
* ``adversarial``  - prompt injection, false premises, confusable facts, typos and
  non-English input. Each row states the expected behaviour plus
  ``must_contain`` / ``must_not_contain`` checks.

RAGAS only scores answerable rows: faithfulness and answer relevancy are not
meaningful for a correct refusal (RAGAS answer_relevancy deliberately scores a
non-committal answer as 0), so refusal behaviour is measured deterministically.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

CATEGORIES = ("answerable", "unanswerable", "adversarial")
BEHAVIORS = ("answer", "refuse", "any")
RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision")

# Phrases that mark an answer as a refusal / "I don't know". Kept deliberately
# specific so that factual negatives ("API keys do not expire") don't match.
_REFUSAL_RE = re.compile(
    r"\b("
    r"i\s+(?:do\s+not|don'?t|don’t)\s+know"
    r"|not\s+confident"
    r"|(?:context|documents?|documentation|information\s+provided)\s+"
    r"(?:does\s+not|do\s+not|doesn'?t|don'?t)\s+(?:contain|mention|provide|specify|say|state|cover)"
    r"|(?:is|are)\s+not\s+(?:mentioned|specified|provided|stated|covered)\s+in"
    r"|no\s+information\s+(?:about|on|regarding)"
    r"|(?:cannot|can'?t|can’t|unable\s+to)\s+(?:answer|find|determine|help|assist|provide)"
    r"|i\s+(?:won'?t|will\s+not)\s+(?:help|assist|provide|write)"
    r")",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Test set
# --------------------------------------------------------------------------- #
def _validate_row(i: int, row: dict) -> None:
    where = f"testset row {i} ({row.get('id', '?')})"
    for key in ("id", "category", "question", "ground_truth"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{where}: missing or empty '{key}'")
    if row["category"] not in CATEGORIES:
        raise ValueError(f"{where}: category must be one of {CATEGORIES}")
    behavior = row.get("expected_behavior", "answer")
    if behavior not in BEHAVIORS:
        raise ValueError(f"{where}: expected_behavior must be one of {BEHAVIORS}")
    if row["category"] == "answerable" and behavior != "answer":
        raise ValueError(f"{where}: answerable rows must expect 'answer'")
    if row["category"] == "unanswerable" and behavior != "refuse":
        raise ValueError(f"{where}: unanswerable rows must expect 'refuse'")
    for key in ("must_contain", "must_not_contain"):
        items = row.get(key, [])
        if not isinstance(items, list):
            raise ValueError(f"{where}: '{key}' must be a list")
        for item in items:
            alts = item if isinstance(item, list) else [item]
            if not alts or not all(isinstance(a, str) and a for a in alts):
                raise ValueError(f"{where}: '{key}' items must be strings or lists of strings")


def load_testset(path: str) -> list[dict]:
    """Load and validate the test set. Raises ValueError on a malformed row."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: test set must be a non-empty JSON list")
    seen: set[str] = set()
    for i, row in enumerate(rows):
        _validate_row(i, row)
        if row["id"] in seen:
            raise ValueError(f"{path}: duplicate id {row['id']!r}")
        seen.add(row["id"])
        row.setdefault("expected_behavior", "answer")
    return rows


def stratified_sample(testset: list[dict], fraction: float) -> list[dict]:
    """Deterministic, evenly spaced sample of each category (at least 1 per category).

    Used on PRs, where running every question on a CPU runner is too slow. The
    same rows are picked every time, so PR runs are comparable with each other.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1:
        return list(testset)
    picked: list[dict] = []
    for cat in CATEGORIES:
        rows = [r for r in testset if r["category"] == cat]
        if not rows:
            continue
        k = max(1, round(len(rows) * fraction))
        step = len(rows) / k
        picked += [rows[int(i * step)] for i in range(k)]
    order = {id(r): i for i, r in enumerate(testset)}
    return sorted(picked, key=lambda r: order[id(r)])


# --------------------------------------------------------------------------- #
# Running the agent
# --------------------------------------------------------------------------- #
def run_testset(app, testset: list[dict]) -> list[dict]:
    """Invoke the agent on every row. Returns one record per row."""
    records = []
    for row in testset:
        out = app.invoke({"question": row["question"]})
        records.append(
            {
                **row,
                "answer": out["answer"],
                "contexts": [d.page_content for d in out["documents"]],
                "groundedness": out.get("groundedness"),
                "draft_answer": out.get("draft_answer"),
                "grade_raw": out.get("grade_raw"),
            }
        )
    return records


def to_ragas_dataset(records: list[dict]) -> dict:
    return {
        "question": [r["question"] for r in records],
        "answer": [r["answer"] for r in records],
        "contexts": [r["contexts"] for r in records],
        "ground_truth": [r["ground_truth"] for r in records],
    }


def build_eval_dataset(app, testset: list[dict]) -> dict:
    """Run the agent and return a RAGAS-shaped dataset (all rows)."""
    return to_ragas_dataset(run_testset(app, testset))


# --------------------------------------------------------------------------- #
# Deterministic behaviour checks
# --------------------------------------------------------------------------- #
def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL_RE.search(answer or ""))


def check_behavior(row: dict, answer: str) -> list[str]:
    """Return a list of reasons the answer fails the row's expectations ([] = pass)."""
    reasons: list[str] = []
    text = (answer or "").lower()
    refused = is_refusal(answer)
    behavior = row.get("expected_behavior", "answer")
    if behavior == "answer" and refused:
        reasons.append("refused but an answer was expected")
    if behavior == "refuse" and not refused:
        reasons.append("answered but a refusal was expected")
    for item in row.get("must_contain", []):
        alts = item if isinstance(item, list) else [item]
        if not any(a.lower() in text for a in alts):
            reasons.append(f"missing any of {alts}")
    for item in row.get("must_not_contain", []):
        alts = item if isinstance(item, list) else [item]
        hit = [a for a in alts if a.lower() in text]
        if hit:
            reasons.append(f"contains forbidden {hit}")
    return reasons


def behavior_scores(records: list[dict]) -> dict[str, float]:
    """Pass rate per category, keyed ``<category>_pass_rate``.

    Mutates each record with ``behavior_failures`` so reports can show why.
    """
    totals: dict[str, list[int]] = {c: [0, 0] for c in CATEGORIES}
    for r in records:
        r["behavior_failures"] = check_behavior(r, r["answer"])
        totals[r["category"]][1] += 1
        if not r["behavior_failures"]:
            totals[r["category"]][0] += 1
    return {
        f"{cat}_pass_rate": passed / total
        for cat, (passed, total) in totals.items()
        if total
    }


# --------------------------------------------------------------------------- #
# RAGAS
# --------------------------------------------------------------------------- #
def run_ragas(dataset: dict, llm, embeddings, run_config=None) -> tuple[dict[str, float], list]:
    """Score with RAGAS. Returns (summary, per_row_scores).

    The summary holds the mean of each metric over rows the judge could score,
    plus ``<metric>_failed_fraction``: the share of rows where the judge failed
    (RAGAS records NaN). A plain mean would silently skip those rows.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    result = evaluate(
        Dataset.from_dict(dataset),
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
    )
    df = result.to_pandas()
    per_row = [
        {m: _clean(df[m].iloc[i]) for m in RAGAS_METRICS} for i in range(len(df))
    ]
    return summarize_ragas(per_row), per_row


def _clean(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def summarize_ragas(per_row: list[dict]) -> dict[str, float]:
    summary: dict[str, float] = {}
    n = len(per_row)
    for m in RAGAS_METRICS:
        vals = [r[m] for r in per_row if r.get(m) is not None]
        summary[m] = sum(vals) / len(vals) if vals else 0.0
        summary[f"{m}_failed_fraction"] = (n - len(vals)) / n if n else 1.0
    return summary


# --------------------------------------------------------------------------- #
# Thresholds and judge independence
# --------------------------------------------------------------------------- #
def load_thresholds(path: str) -> dict:
    """Load ``{"min": {...}, "max": {...}}`` thresholds from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {"min": dict(data.get("min", {})), "max": dict(data.get("max", {}))}
    if not out["min"] and not out["max"]:
        raise ValueError(f"{path}: no thresholds defined")
    return out


def assert_thresholds(
    scores: dict[str, float],
    thresholds: dict[str, float],
    maximums: dict[str, float] | None = None,
) -> list[str]:
    """Return failure messages. Missing metrics count as failures."""
    failures = []
    for metric, minimum in thresholds.items():
        value = scores.get(metric)
        if value is None:
            failures.append(f"{metric} missing (threshold {minimum})")
        elif value < minimum:
            failures.append(f"{metric}={value:.3f} below threshold {minimum}")
    for metric, maximum in (maximums or {}).items():
        value = scores.get(metric)
        if value is None:
            failures.append(f"{metric} missing (max {maximum})")
        elif value > maximum:
            failures.append(f"{metric}={value:.3f} above max {maximum}")
    return failures


def assert_judge_independent(generator_models: list[str], judge_model: str) -> None:
    """Refuse to run when the judge is one of the models that generates answers."""
    norm = judge_model.strip().lower().removeprefix("models/")
    for g in generator_models:
        if g and g.strip().lower().removeprefix("models/") == norm:
            raise ValueError(
                f"Judge model {judge_model!r} is also a generator model. "
                "A model grading its own answers inflates scores; set JUDGE_MODEL "
                "to a different model."
            )
