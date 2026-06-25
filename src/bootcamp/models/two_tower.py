"""Two-tower retrieval model (Day 7).

Separate user and item encoders; similarity = dot product of L2-normalized embeddings.
Trained with in-batch / sampled negatives. Powers the cheap recall stage of the funnel
(see docs/recsys_architecture.md).

MANUAL-FIRST.
"""

from __future__ import annotations


class TwoTower:
    """User tower + item tower → dot-product similarity.

    TODO(Day 7):
      - user_tower: encode user features / behavior summary -> d-dim embedding
      - item_tower: encode item features -> d-dim embedding
      - score(u, i) = <u_emb, i_emb>; train with in-batch negatives (softmax over batch)
      - watch for: temperature, normalization, and the sampled-softmax bias correction
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 7): implement TwoTower")
