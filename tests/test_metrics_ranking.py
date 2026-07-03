import pytest

from bootcamp.metrics.ranking import hit_at_k, recall_at_k, dcg_at_k, ndcg_at_k
import math


def test_hit_at_k_hit_inside_top_k():
    recommended = [10, 20, 30, 40]
    relevant = {20, 50}

    assert hit_at_k(recommended, relevant, k=2) == pytest.approx(1.0)


def test_hit_at_k_miss_outside_top_k():
    recommended = [10, 20, 30, 40]
    relevant = {30}

    assert hit_at_k(recommended, relevant, k=2) == pytest.approx(0.0)


def test_hit_at_k_empty_relevant_items():
    recommended = [10, 20, 30]
    relevant = set()

    assert hit_at_k(recommended, relevant, k=3) == pytest.approx(0.0)


def test_hit_at_k_k_larger_than_recommendations():
    recommended = [10, 20]
    relevant = {20}

    assert hit_at_k(recommended, relevant, k=10) == pytest.approx(1.0)


def test_hit_at_k_rejects_non_positive_k():
    with pytest.raises(ValueError):
        hit_at_k([10, 20], {10}, k=0)


def test_recall_at_k_partial_recall():
    recommended = [10, 20, 30, 40]
    relevant = {20, 50}

    assert recall_at_k(recommended, relevant, k=2) == pytest.approx(0.5)


def test_recall_at_k_full_recall():
    recommended = [10, 20, 30, 40]
    relevant = {20, 30}

    assert recall_at_k(recommended, relevant, k=3) == pytest.approx(1.0)


def test_recall_at_k_zero_recall():
    recommended = [10, 20, 30, 40]
    relevant = {50, 60}

    assert recall_at_k(recommended, relevant, k=3) == pytest.approx(0.0)


def test_recall_at_k_empty_relevant_items_returns_zero():
    recommended = [10, 20, 30]
    relevant = set()

    assert recall_at_k(recommended, relevant, k=3) == pytest.approx(0.0)


def test_recall_at_k_k_larger_than_recommendations():
    recommended = [10, 20]
    relevant = {10, 20, 30}

    assert recall_at_k(recommended, relevant, k=10) == pytest.approx(2 / 3)


def test_recall_at_k_deduplicates_recommended_items():
    recommended = [10, 10, 10, 20]
    relevant = {10, 20}

    # Top 3 contains only item 10 as a unique relevant item.
    assert recall_at_k(recommended, relevant, k=3) == pytest.approx(0.5)


def test_recall_at_k_rejects_non_positive_k():
    with pytest.raises(ValueError):
        recall_at_k([10, 20], {10}, k=0)
    
def test_dcg_at_k_binary_relevance():
    relevances = [1, 0, 1]

    # DCG@3 = (2^1 - 1)/log2(2) + 0/log2(3) + (2^1 - 1)/log2(4)
    #       = 1 + 0 + 0.5
    assert dcg_at_k(relevances, k=3) == pytest.approx(1.5)


def test_dcg_at_k_graded_relevance():
    relevances = [3, 2, 0]

    # DCG@3 = (2^3 - 1)/log2(2) + (2^2 - 1)/log2(3) + 0
    expected = 7 / 1 + 3 / math.log2(3)
    assert dcg_at_k(relevances, k=3) == pytest.approx(expected)


def test_dcg_at_k_respects_k():
    relevances = [1, 1, 1]

    # Only first two positions.
    expected = 1 / 1 + 1 / math.log2(3)
    assert dcg_at_k(relevances, k=2) == pytest.approx(expected)


def test_dcg_at_k_k_larger_than_relevances():
    relevances = [1, 0, 1]

    assert dcg_at_k(relevances, k=10) == pytest.approx(1.5)


def test_dcg_at_k_rejects_non_positive_k():
    with pytest.raises(ValueError):
        dcg_at_k([1, 0, 1], k=0)


def test_ndcg_at_k_perfect_ranking():
    relevances = [3, 2, 1]

    assert ndcg_at_k(relevances, k=3) == pytest.approx(1.0)


def test_ndcg_at_k_imperfect_binary_ranking():
    relevances = [1, 0, 1]

    actual = 1 + 0 + 1 / math.log2(4)
    ideal = 1 + 1 / math.log2(3)

    assert ndcg_at_k(relevances, k=3) == pytest.approx(actual / ideal)


def test_ndcg_at_k_zero_ideal_dcg_returns_zero():
    relevances = [0, 0, 0]

    assert ndcg_at_k(relevances, k=3) == pytest.approx(0.0)


def test_ndcg_at_k_respects_k():
    relevances = [0, 1, 1]

    actual = dcg_at_k(relevances, k=2)
    ideal = dcg_at_k(sorted(relevances, reverse=True), k=2)

    assert ndcg_at_k(relevances, k=2) == pytest.approx(actual / ideal)


def test_ndcg_at_k_rejects_non_positive_k():
    with pytest.raises(ValueError):
        ndcg_at_k([1, 0, 1], k=0)