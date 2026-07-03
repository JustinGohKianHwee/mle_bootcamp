"""Candidate generation utilities for Day 7 retrieval.

Goal:
- Take retrieval scores from the two-tower model.
- Optionally mask already-seen items.
- Return top-k candidate item IDs and scores.

This file is intentionally model-agnostic:
- It does not train the two-tower model.
- It does not know about ranking.
- It only turns scores into candidate IDs.
"""

from __future__ import annotations

import torch


def _check_scores(scores: torch.Tensor) -> None:
    """Validate retrieval score matrix.

    Expected:
        scores: (B, N)

    Where:
        B = number of users / requests
        N = number of items in catalog or candidate pool
    """
    if not isinstance(scores, torch.Tensor):
        raise TypeError(f"scores must be a torch.Tensor, got {type(scores)}")

    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D with shape (B, N), got {tuple(scores.shape)}")

    if scores.shape[0] == 0:
        raise ValueError("scores must have at least one user row")

    if scores.shape[1] == 0:
        raise ValueError("scores must have at least one item column")

    if not torch.is_floating_point(scores):
        raise TypeError(f"scores must be floating point, got dtype={scores.dtype}")


def _check_k(k: int, num_items: int) -> None:
    """Validate top-k value."""
    if not isinstance(k, int):
        raise TypeError(f"k must be an int, got {type(k)}")

    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")

    if k > num_items:
        raise ValueError(f"k must be <= num_items={num_items}, got {k}")


def _check_seen_mask(seen_mask: torch.Tensor, scores: torch.Tensor) -> None:
    """Validate seen-item mask.

    Expected:
        seen_mask: (B, N), bool

    Meaning:
        seen_mask[b, n] = True means user/request b has already seen item n,
        so item n should be excluded from retrieval for that user.
    """
    if not isinstance(seen_mask, torch.Tensor):
        raise TypeError(f"seen_mask must be a torch.Tensor, got {type(seen_mask)}")

    if seen_mask.shape != scores.shape:
        raise ValueError(
            "seen_mask must have same shape as scores, "
            f"got seen_mask={tuple(seen_mask.shape)}, scores={tuple(scores.shape)}"
        )

    if seen_mask.dtype != torch.bool:
        raise TypeError(f"seen_mask must have dtype torch.bool, got {seen_mask.dtype}")


def mask_seen_items(
    scores: torch.Tensor,
    seen_mask: torch.Tensor | None = None,
    mask_value: float = float("-inf"),
) -> torch.Tensor:
    """Mask already-seen items before top-k retrieval.

    Parameters
    ----------
    scores:
        Retrieval scores of shape (B, N).
    seen_mask:
        Optional bool tensor of shape (B, N).
        True means "exclude this item for this user."
    mask_value:
        Value assigned to masked items. Usually -inf.

    Returns
    -------
    masked_scores:
        Tensor of shape (B, N).

    Notes
    -----
    Do not mutate the original scores tensor in-place.
    Returning a new tensor makes testing/debugging safer.
    """
    _check_scores(scores)

    if seen_mask is None:
        return scores

    _check_seen_mask(seen_mask, scores)

    
    masked_scores = scores.masked_fill(seen_mask, mask_value)
    return masked_scores
    

def retrieve_topk_from_scores(
    scores: torch.Tensor,
    k: int,
    seen_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return top-k item IDs and scores from a score matrix.

    Parameters
    ----------
    scores:
        Shape: (B, N)
        scores[b, n] = retrieval score for user/request b and item n.
    k:
        Number of candidates to retrieve per user.
    seen_mask:
        Optional bool tensor of shape (B, N).
        True means item n should be excluded for user b.

    Returns
    -------
    top_item_ids:
        Shape: (B, K)
        Item indices with highest retrieval scores.
    top_scores:
        Shape: (B, K)
        Scores corresponding to top_item_ids.

    Example
    -------
    scores:
        [[0.1, 0.9, 0.2],
         [0.8, 0.3, 0.4]]

    k = 2

    top_item_ids:
        [[1, 2],
         [0, 2]]

    top_scores:
        [[0.9, 0.2],
         [0.8, 0.4]]
    """
    _check_scores(scores)
    _check_k(k, num_items=scores.shape[1])

    if seen_mask is not None:
        scores = mask_seen_items(scores,seen_mask)
    
    top_scores,top_item_ids = torch.topk(scores, k=k, dim=1)

    return top_item_ids,top_scores
    

@torch.no_grad()
def retrieve_topk_for_users(
    model,
    user_ids: torch.Tensor,
    k: int,
    seen_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retrieve top-k items for users using a two-tower model.

    Parameters
    ----------
    model:
        A model with method:
            score_all_items(user_ids) -> scores of shape (B, num_items)
    user_ids:
        Shape: (B,)
    k:
        Number of candidates to retrieve per user.
    seen_mask:
        Optional bool tensor of shape (B, num_items).

    Returns
    -------
    top_item_ids:
        Shape: (B, K)
    top_scores:
        Shape: (B, K)

    Notes
    -----
    This is brute-force retrieval:
        user_emb @ all_item_emb.T

    Fine for Day 7.
    Production systems usually use ANN indexes after item embeddings are precomputed.
    """
    scores = model.score_all_items(user_ids)
    top_item_ids, top_scores = retrieve_topk_from_scores(scores, k, seen_mask)
    return top_item_ids, top_scores