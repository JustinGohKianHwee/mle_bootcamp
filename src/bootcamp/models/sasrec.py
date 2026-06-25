"""SASRec — Self-Attentive Sequential Recommendation (Day 4).

Paper: Kang & McAuley, 2018. Causal (left-to-right) self-attention over a user's behavior
sequence to predict the next item.

MANUAL-FIRST. Reuses TransformerBlock with a causal mask.
"""

from __future__ import annotations


class SASRec:
    """Causal self-attention next-item recommender.

    Architecture sketch:
        item embedding (+ positional) -> N causal transformer blocks
        -> predict next item at each position (shared embedding / dot-product over items)

    TODO(Day 4):
      - item + positional embeddings
      - causal-masked transformer stack
      - next-item scoring head (often tied to item embeddings)
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 4): implement SASRec")
