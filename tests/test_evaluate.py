from rag.evaluate import load_testset, assert_thresholds


def test_testset_loads_with_required_keys():
    ts = load_testset("eval/testset.json")
    assert len(ts) >= 6
    assert all("question" in r and "ground_truth" in r for r in ts)


def test_threshold_failures_reported():
    scores = {"faithfulness": 0.5, "answer_relevancy": 0.9, "context_precision": 0.9}
    fails = assert_thresholds(scores, {"faithfulness": 0.7})
    assert len(fails) == 1 and "faithfulness" in fails[0]


def test_threshold_pass_empty():
    scores = {"faithfulness": 0.8}
    assert assert_thresholds(scores, {"faithfulness": 0.7}) == []
