"""Behavior-sequence dataset for sequential recommenders (Days 4–6).

Turns per-user time-ordered events into fixed-length training sequences for next-item
(SASRec, causal) and masked-item (BERT4Rec, Cloze) objectives.

Key correctness concerns (let the day's review catch these):
- strict time ordering; no future leakage into the past
- left-padding/truncation to a max sequence length
- correct target construction (shift-by-one for causal; masked positions for Cloze)
"""

from __future__ import annotations

# NOTE: torch import is deferred to implementation time so the package imports without it.


class NextItemDataset:
    """Causal next-item dataset (SASRec-style).

    For a sequence [i1, i2, ..., iN], inputs are [i1..i_{N-1}] and targets are
    [i2..iN] (predict the next item at each position).

    TODO(Day 4): implement __init__/__len__/__getitem__ with padding + masking.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 4): implement NextItemDataset")


class MaskedItemDataset:
    """Masked-item (Cloze) dataset (BERT4Rec-style).

    Randomly masks positions in the sequence; the model predicts the masked items using
    bidirectional context.

    TODO(Day 5): implement masking strategy (mask ratio, special [MASK] id) + targets.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 5): implement MaskedItemDataset")
