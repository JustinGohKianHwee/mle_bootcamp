"""Ranking model for CTR/CVR/GMV (Day 7).

Scores (user, item, context) feature combinations for the heavy ranking stage. Start with
an MLP head; optionally add a behavior-sequence transformer encoder (BST-style).

MANUAL-FIRST.
"""

from __future__ import annotations


class MLPRanker:
    """Feature-cross MLP ranker.

    TODO(Day 7):
      - embed categorical features (user/item/category/brand/price), concat with dense
      - MLP -> logit; sigmoid for CTR/CVR
      - consider a multi-task head (CTR + CVR) once single-task works
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 7): implement MLPRanker")
