"""Ranking metrics for recommender-system evaluation.

Day 8 manual implementation.

Metrics:
- Hit@K: did we retrieve at least one relevant item in top K?
- Recall@K: what fraction of relevant items did we retrieve in top K?
"""

from __future__ import annotations

from collections.abc import Sequence, Set
import math


def hit_at_k(
    recommended_items: Sequence[object],
    relevant_items: Set[object],
    k: int,
) -> float:
    """Compute Hit@K.

    Args:
        recommended_items: Ranked list of recommended item IDs, best first.
        relevant_items: Set of relevant item IDs.
        k: Evaluate only the top K recommendations.

    Returns:
        1.0 if any relevant item appears in top K, else 0.0.

    Raises:
        ValueError: If k <= 0.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    top_k = recommended_items[:k]
    for item in top_k:
        if item in relevant_items:
            return 1.0
    return 0.0


def recall_at_k(
    recommended_items: Sequence[object],
    relevant_items: Set[object],
    k: int,
) -> float:
    """Compute Recall@K.

    Args:
        recommended_items: Ranked list of recommended item IDs, best first.
        relevant_items: Set of relevant item IDs.
        k: Evaluate only the top K recommendations.

    Returns:
        Fraction of relevant items retrieved in top K.

    Raises:
        ValueError: If k <= 0.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    # Convention:
    # if there are no relevant items, recall is 0.0
    if len(relevant_items) == 0:
        return 0.0
    top_k = recommended_items[:k]
    top_k = set(top_k)
    hits = 0
    for item in top_k:
        if item in relevant_items:
            hits += 1
    return hits / len(relevant_items)

def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Compute Discounted Cumulative Gain at K.

    Args:
        relevances: Relevance scores in ranked order, best item first.
            Can be binary, e.g. [1, 0, 1], or graded, e.g. [3, 2, 0].
        k: Evaluate only the top K positions.

    Returns:
        DCG@K.

    Raises:
        ValueError: If k <= 0.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    total = 0.0

    for rank, relevance in enumerate(relevances[:k], start=1):
        gain = (2 ** relevance) - 1
        discount = math.log2(rank + 1)
        total += gain / discount

    return total


def ndcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain at K.

    Args:
        relevances: Relevance scores in ranked order, best item first.
        k: Evaluate only the top K positions.

    Returns:
        NDCG@K in [0, 1] when relevances are non-negative.
        If ideal DCG is 0, returns 0.0.

    Raises:
        ValueError: If k <= 0.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    actual_dcg = dcg_at_k(relevances, k)
    ideal_relevances = sorted(relevances, reverse=True)
    ideal_dcg = dcg_at_k(ideal_relevances, k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg