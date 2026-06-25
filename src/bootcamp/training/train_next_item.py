"""Training loop for causal next-item models (SASRec) — Day 4.

MANUAL-FIRST. Skeleton only: wire dataset -> model -> loss -> optimizer, move to CUDA,
log loss and a ranking metric (Recall@K / NDCG@K) on a held-out split.
"""

from __future__ import annotations


def train(config=None):
    """Train a next-item recommender on synthetic sessions.

    TODO(Day 4):
      - device = "cuda" if available else "cpu"
      - build NextItemDataset + DataLoader (synthetic data only)
      - SASRec model -> bpr_loss or sampled_softmax_loss
      - optimizer (Adam), train loop, periodic eval (Recall@K, NDCG@K)
      - record VRAM and step time in your day note
    """
    raise NotImplementedError("TODO(Day 4): implement next-item training loop")


if __name__ == "__main__":
    train()
