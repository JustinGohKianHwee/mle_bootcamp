"""Training loop for masked-item models (BERT4Rec) — Day 5.

MANUAL-FIRST. Skeleton only. Compare causal vs masked training speed/quality against
train_next_item.py (record numbers in your day note).
"""

from __future__ import annotations


def train(config=None):
    """Train a masked-item (Cloze) recommender on synthetic sessions.

    TODO(Day 5):
      - MaskedItemDataset (random masking, [MASK] id) + DataLoader
      - BERT4Rec model -> cross-entropy at masked positions only
      - optimizer, train loop, eval (predict masked / next item)
      - benchmark vs causal training (Day 5 goal)
    """
    raise NotImplementedError("TODO(Day 5): implement masked-item training loop")


if __name__ == "__main__":
    train()
