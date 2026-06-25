"""NDCG@K (Day 8).

MANUAL-FIRST.
    DCG@K  = sum_{i=1..K} (2^rel_i - 1) / log2(i + 1)
    NDCG@K = DCG@K / IDCG@K      (IDCG = DCG of the ideal ordering)
"""

from __future__ import annotations


def dcg_at_k(relevances, k):
    """Discounted Cumulative Gain over the first k items (relevances in ranked order).

    TODO(Day 8): implement; mind the log2(i+1) discount with 1-based i.
    """
    raise NotImplementedError("TODO(Day 8): implement dcg_at_k")


def ndcg_at_k(relevances, k):
    """NDCG@K = DCG@K / IDCG@K. Return 0.0 when IDCG is 0 (no relevant items).

    TODO(Day 8): implement using dcg_at_k on the actual and ideally-sorted relevances.
    """
    raise NotImplementedError("TODO(Day 8): implement ndcg_at_k")
