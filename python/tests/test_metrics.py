import math

import numpy as np
import pytest

from lodestone import metrics


def test_ndcg_uses_linear_gain_and_all_judged_documents() -> None:
    judged = {"a": 2, "b": 1, "c": 0, "z": 1}
    # DCG: b at rank 1 (1/1) + a at rank 3 (2/2) = 2. Ideal: 2, 1, 1 at ranks 1-3.
    ideal = 2 + 1 / math.log2(3) + 1 / 2
    assert metrics.ndcg(["b", "x", "a"], judged, 3) == pytest.approx(2 / ideal)


def test_ndcg_cuts_at_k() -> None:
    assert metrics.ndcg(["x", "a"], {"a": 1}, 1) == 0.0
    assert metrics.ndcg(["a", "x"], {"a": 1}, 1) == 1.0


def test_recall_counts_relevant_documents_only() -> None:
    judged = {"a": 2, "b": 1, "c": 0, "z": 1}
    assert metrics.recall(["b", "c", "a"], judged, 3) == pytest.approx(2 / 3)
    assert metrics.recall(["b", "c", "a"], judged, 1) == pytest.approx(1 / 3)


def test_queries_without_relevant_documents_are_not_scored() -> None:
    qrels = {"q1": {"a": 1}, "q2": {"b": 0}, "q0": {"c": 2}}
    assert metrics.scored_queries(qrels) == ["q0", "q1"]
    ids, values = metrics.per_query({"q1": ["a"]}, qrels, "ndcg", 10)
    assert ids == ["q0", "q1"]
    # q0 retrieved nothing and scores 0.
    assert values.tolist() == [0.0, 1.0]


def test_paired_bootstrap_of_identical_systems_is_zero() -> None:
    a = np.linspace(0, 1, 50)
    r = metrics.paired_bootstrap(a, a.copy(), resamples=500)
    assert r["delta"] == 0.0
    assert r["ci_low"] == 0.0
    assert r["ci_high"] == 0.0


def test_paired_bootstrap_of_a_constant_shift_is_that_shift() -> None:
    rng = np.random.default_rng(1)
    a = rng.random(80)
    r = metrics.paired_bootstrap(a, a + 0.25, resamples=500)
    assert r["delta"] == pytest.approx(0.25)
    assert r["ci_low"] == pytest.approx(0.25)
    assert r["ci_high"] == pytest.approx(0.25)


def test_paired_bootstrap_interval_contains_the_mean_and_is_seeded() -> None:
    rng = np.random.default_rng(2)
    a = rng.random(200)
    b = a + rng.normal(0.05, 0.1, 200)
    r1 = metrics.paired_bootstrap(a, b, resamples=2000, seed=3)
    r2 = metrics.paired_bootstrap(a, b, resamples=2000, seed=3)
    assert r1 == r2
    assert r1["ci_low"] < r1["delta"] < r1["ci_high"]


def test_paired_bootstrap_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        metrics.paired_bootstrap(np.zeros(3), np.zeros(4))
