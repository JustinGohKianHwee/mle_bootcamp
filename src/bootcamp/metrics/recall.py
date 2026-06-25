"""Recall@K and Hit@K (Day 8). MANUAL-FIRST."""

from __future__ import annotations


def recall_at_k(ranked_items, relevant_items, k):
    """Fraction of relevant items present in the top-k ranked items.

    TODO(Day 8): |top_k ∩ relevant| / |relevant|. Define behavior when relevant is empty.
    """
    raise NotImplementedError("TODO(Day 8): implement recall_at_k")


def hit_at_k(ranked_items, relevant_items, k):
    """1.0 if any relevant item is in the top-k, else 0.0.

    TODO(Day 8): implement.
    """
    raise NotImplementedError("TODO(Day 8): implement hit_at_k")
