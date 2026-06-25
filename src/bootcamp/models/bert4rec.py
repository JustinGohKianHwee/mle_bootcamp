"""BERT4Rec — masked-item (Cloze) sequential recommendation (Day 5).

Paper: Sun et al., 2019. Bidirectional self-attention; randomly mask items in the sequence
and predict them from both-side context.

MANUAL-FIRST. Key contrast with SASRec: NO causal mask (bidirectional), masked-LM-style
training objective.
"""

from __future__ import annotations


class BERT4Rec:
    """Bidirectional transformer with masked-item prediction.

    TODO(Day 5):
      - item + positional embeddings + a special [MASK] token id
      - bidirectional (un-masked) transformer stack
      - predict items only at masked positions (Cloze objective)
      - inference: append [MASK] at the end to predict the next item
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 5): implement BERT4Rec")
