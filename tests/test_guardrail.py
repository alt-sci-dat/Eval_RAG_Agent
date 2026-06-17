from rag.guardrail import parse_score, apply

NOT_CONFIDENT = "I'm not confident enough to answer this from the documents."


def test_parse_score_from_messy_text():
    assert parse_score("Groundedness: 0.85 because ...") == 0.85
    assert parse_score("0.4") == 0.4
    assert parse_score("no number here") == 0.0


def test_parse_score_bare_decimal_and_bounds():
    # LLMs commonly drop the leading zero; must not read ".85" as 0.0
    assert parse_score("score: .85") == 0.85
    assert parse_score("1.0") == 1.0
    assert parse_score("**0.6**") == 0.6
    assert parse_score("0") == 0.0
    assert parse_score("1") == 1.0


def test_apply_below_threshold_overrides():
    confident, override = apply(0.5, 0.7)
    assert confident is False
    assert override == NOT_CONFIDENT


def test_apply_at_or_above_threshold_passes():
    confident, override = apply(0.8, 0.7)
    assert confident is True
    assert override is None
