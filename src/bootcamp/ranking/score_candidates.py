"""Utilities for scoring retrieved candidates with a ranker.

Day 7 funnel:

1. Retrieval:
   user -> top-k candidate item IDs

2. Ranking:
   score each retrieved user-item pair using richer item features

This module connects the two stages.
"""

from __future__ import annotations

import torch


def _check_user_ids(user_ids: torch.Tensor) -> None:
    """Expected user_ids: (B,), torch.long."""
    if not isinstance(user_ids, torch.Tensor):
        raise TypeError(f"user_ids must be a torch.Tensor, got {type(user_ids)}")

    if user_ids.ndim != 1:
        raise ValueError(f"user_ids must be 1D with shape (B,), got {tuple(user_ids.shape)}")

    if user_ids.dtype != torch.long:
        raise TypeError(f"user_ids must have dtype torch.long, got {user_ids.dtype}")

    if user_ids.numel() == 0:
        raise ValueError("user_ids cannot be empty")


def _check_candidate_item_ids(candidate_item_ids: torch.Tensor) -> None:
    """Expected candidate_item_ids: (B, K), torch.long."""
    if not isinstance(candidate_item_ids, torch.Tensor):
        raise TypeError(
            f"candidate_item_ids must be a torch.Tensor, got {type(candidate_item_ids)}"
        )

    if candidate_item_ids.ndim != 2:
        raise ValueError(
            "candidate_item_ids must be 2D with shape (B, K), "
            f"got {tuple(candidate_item_ids.shape)}"
        )

    if candidate_item_ids.dtype != torch.long:
        raise TypeError(
            f"candidate_item_ids must have dtype torch.long, got {candidate_item_ids.dtype}"
        )

    if candidate_item_ids.shape[0] == 0:
        raise ValueError("candidate_item_ids must have at least one user row")

    if candidate_item_ids.shape[1] == 0:
        raise ValueError("candidate_item_ids must have at least one candidate column")


def _check_feature_table(name: str, table: torch.Tensor) -> None:
    """Expected item feature table: (num_items,), torch.long.

    Example:
        item_categories[item_id] -> category_id
    """
    if not isinstance(table, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(table)}")

    if table.ndim != 1:
        raise ValueError(f"{name} must be 1D with shape (num_items,), got {tuple(table.shape)}")

    if table.dtype != torch.long:
        raise TypeError(f"{name} must have dtype torch.long, got {table.dtype}")

    if table.numel() == 0:
        raise ValueError(f"{name} cannot be empty")


def score_retrieved_candidates(
    ranker,
    user_ids: torch.Tensor,
    candidate_item_ids: torch.Tensor,
    item_categories: torch.Tensor,
    item_brands: torch.Tensor,
    item_price_buckets: torch.Tensor,
) -> torch.Tensor:
    """Score retrieved candidates using the ranker.

    Parameters
    ----------
    ranker:
        RankerMLP-like model.

    user_ids:
        Shape: (B,)

    candidate_item_ids:
        Shape: (B, K)

    item_categories:
        Shape: (num_items,)
        item_categories[item_id] gives category_id.

    item_brands:
        Shape: (num_items,)
        item_brands[item_id] gives brand_id.

    item_price_buckets:
        Shape: (num_items,)
        item_price_buckets[item_id] gives price_bucket_id.

    Returns
    -------
    ranker_scores:
        Shape: (B, K)

    Meaning
    -------
    ranker_scores[b, k] =
        ranker score for user b and candidate item k.
    """
    _check_user_ids(user_ids)
    _check_candidate_item_ids(candidate_item_ids)
    _check_feature_table("item_categories", item_categories)
    _check_feature_table("item_brands", item_brands)
    _check_feature_table("item_price_buckets", item_price_buckets)

    if candidate_item_ids.shape[0] != user_ids.shape[0]:
        raise ValueError(
            "candidate_item_ids first dimension must match user_ids length, "
            f"got candidate_item_ids={tuple(candidate_item_ids.shape)}, "
            f"user_ids={tuple(user_ids.shape)}"
        )


    b, k = candidate_item_ids.shape
    flat_candidate_item_ids = candidate_item_ids.reshape(-1)
    flat_user_ids = user_ids.repeat_interleave(k)
    flat_categories = item_categories[flat_candidate_item_ids]
    flat_brands = item_brands[flat_candidate_item_ids]
    flat_price_buckets = item_price_buckets[flat_candidate_item_ids]

    flat_scores = ranker(
        flat_user_ids,
        flat_candidate_item_ids,
        flat_categories,
        flat_brands,
        flat_price_buckets
    )

    ranker_scores = flat_scores.reshape(b,k)
    return ranker_scores


    
def rerank_by_ranker_scores(
    candidate_item_ids: torch.Tensor,
    ranker_scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort retrieved candidates by ranker score.

    Parameters
    ----------
    candidate_item_ids:
        Shape: (B, K)

    ranker_scores:
        Shape: (B, K)

    Returns
    -------
    ranked_item_ids:
        Shape: (B, K)

    ranked_scores:
        Shape: (B, K)

    Notes
    -----
    This is still ranking, not final business-rule re-ranking.
    Later re-ranking may add diversity constraints.
    """
    _check_candidate_item_ids(candidate_item_ids)

    if not isinstance(ranker_scores, torch.Tensor):
        raise TypeError(f"ranker_scores must be a torch.Tensor, got {type(ranker_scores)}")

    if ranker_scores.shape != candidate_item_ids.shape:
        raise ValueError(
            "ranker_scores must have same shape as candidate_item_ids, "
            f"got ranker_scores={tuple(ranker_scores.shape)}, "
            f"candidate_item_ids={tuple(candidate_item_ids.shape)}"
        )

    if not torch.is_floating_point(ranker_scores):
        raise TypeError(f"ranker_scores must be floating point, got {ranker_scores.dtype}")

    ranked_scores, order = torch.sort(ranker_scores, dim=1, descending=True)
    ranked_item_ids = torch.gather(candidate_item_ids, dim=1, index=order)
    
    return ranked_item_ids, ranked_scores
