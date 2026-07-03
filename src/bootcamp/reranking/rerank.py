"""Rule-based re-ranking for Day 7.

Re-ranking is the final slate stage after retrieval and ranking.

Input:
    ranked_item_ids: (B, K)
    ranked_scores:   (B, K)

Output:
    final_item_ids:  (B, final_k)
    final_scores:    (B, final_k)

Rules:
- preserve ranker order as much as possible
- remove duplicates
- optionally remove seen items
- optionally cap items per category
"""

from __future__ import annotations

from collections import defaultdict

import torch


def _check_ranked_inputs(
    ranked_item_ids: torch.Tensor,
    ranked_scores: torch.Tensor,
) -> None:
    """Validate ranked candidates.

    Expected:
        ranked_item_ids: (B, K), torch.long
        ranked_scores:   (B, K), floating point
    """
    if not isinstance(ranked_item_ids, torch.Tensor):
        raise TypeError(
            f"ranked_item_ids must be a torch.Tensor, got {type(ranked_item_ids)}"
        )

    if not isinstance(ranked_scores, torch.Tensor):
        raise TypeError(
            f"ranked_scores must be a torch.Tensor, got {type(ranked_scores)}"
        )

    if ranked_item_ids.ndim != 2:
        raise ValueError(
            f"ranked_item_ids must be 2D with shape (B, K), "
            f"got {tuple(ranked_item_ids.shape)}"
        )

    if ranked_scores.ndim != 2:
        raise ValueError(
            f"ranked_scores must be 2D with shape (B, K), "
            f"got {tuple(ranked_scores.shape)}"
        )

    if ranked_item_ids.shape != ranked_scores.shape:
        raise ValueError(
            "ranked_item_ids and ranked_scores must have the same shape, "
            f"got ranked_item_ids={tuple(ranked_item_ids.shape)}, "
            f"ranked_scores={tuple(ranked_scores.shape)}"
        )

    if ranked_item_ids.dtype != torch.long:
        raise TypeError(
            f"ranked_item_ids must have dtype torch.long, got {ranked_item_ids.dtype}"
        )

    if not torch.is_floating_point(ranked_scores):
        raise TypeError(
            f"ranked_scores must be floating point, got {ranked_scores.dtype}"
        )

    if ranked_item_ids.shape[0] == 0:
        raise ValueError("ranked_item_ids must have at least one user row")

    if ranked_item_ids.shape[1] == 0:
        raise ValueError("ranked_item_ids must have at least one candidate column")


def _check_item_categories(item_categories: torch.Tensor) -> None:
    """Validate item category table.

    Expected:
        item_categories: (num_items,), torch.long
    """
    if not isinstance(item_categories, torch.Tensor):
        raise TypeError(
            f"item_categories must be a torch.Tensor, got {type(item_categories)}"
        )

    if item_categories.ndim != 1:
        raise ValueError(
            f"item_categories must be 1D with shape (num_items,), "
            f"got {tuple(item_categories.shape)}"
        )

    if item_categories.dtype != torch.long:
        raise TypeError(
            f"item_categories must have dtype torch.long, got {item_categories.dtype}"
        )

    if item_categories.numel() == 0:
        raise ValueError("item_categories cannot be empty")


def _check_seen_mask(
    seen_mask: torch.Tensor,
    batch_size: int,
    num_items: int,
) -> None:
    """Validate seen mask.

    Expected:
        seen_mask: (B, num_items), bool

    Meaning:
        seen_mask[b, item_id] = True means user b has already seen item_id.
    """
    if not isinstance(seen_mask, torch.Tensor):
        raise TypeError(f"seen_mask must be a torch.Tensor, got {type(seen_mask)}")

    if seen_mask.shape != (batch_size, num_items):
        raise ValueError(
            f"seen_mask must have shape ({batch_size}, {num_items}), "
            f"got {tuple(seen_mask.shape)}"
        )

    if seen_mask.dtype != torch.bool:
        raise TypeError(f"seen_mask must have dtype torch.bool, got {seen_mask.dtype}")


def final_rerank_with_rules(
    ranked_item_ids: torch.Tensor,
    ranked_scores: torch.Tensor,
    item_categories: torch.Tensor,
    final_k: int,
    seen_mask: torch.Tensor | None = None,
    max_per_category: int | None = None,
    padding_item_id: int = -1,
    padding_score: float = float("-inf"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply final deterministic re-ranking rules.

    Parameters
    ----------
    ranked_item_ids:
        Shape: (B, K). Already sorted by ranker score descending.

    ranked_scores:
        Shape: (B, K). Scores aligned with ranked_item_ids.

    item_categories:
        Shape: (num_items,). item_categories[item_id] gives category ID.

    final_k:
        Number of final slate items to return.

    seen_mask:
        Optional bool tensor of shape (B, num_items).
        True means exclude that item for that user.

    max_per_category:
        Optional cap for category diversity.
        Example: max_per_category=2 means no more than 2 items from the same category.

    padding_item_id:
        Used if rules leave fewer than final_k valid items.

    padding_score:
        Score used for padded slots.

    Returns
    -------
    final_item_ids:
        Shape: (B, final_k)

    final_scores:
        Shape: (B, final_k)

    Notes
    -----
    This function uses Python loops intentionally.
    Re-ranking happens after retrieval/ranking, so K is small.
    """
    _check_ranked_inputs(ranked_item_ids, ranked_scores)
    _check_item_categories(item_categories)

    if not isinstance(final_k, int):
        raise TypeError(f"final_k must be an int, got {type(final_k)}")

    if final_k <= 0:
        raise ValueError(f"final_k must be > 0, got {final_k}")

    if final_k > ranked_item_ids.shape[1]:
        raise ValueError(
            f"final_k must be <= number of ranked candidates={ranked_item_ids.shape[1]}, "
            f"got {final_k}"
        )

    if max_per_category is not None:
        if not isinstance(max_per_category, int):
            raise TypeError(
                f"max_per_category must be an int or None, got {type(max_per_category)}"
            )
        if max_per_category <= 0:
            raise ValueError(
                f"max_per_category must be > 0, got {max_per_category}"
            )

    B, K = ranked_item_ids.shape
    num_items = item_categories.shape[0]

    if torch.any(ranked_item_ids < 0):
        raise ValueError("ranked_item_ids contains negative item IDs")

    if torch.any(ranked_item_ids >= num_items):
        raise ValueError(
            f"ranked_item_ids contains IDs >= num_items={num_items}"
        )

    if seen_mask is not None:
        _check_seen_mask(seen_mask, batch_size=B, num_items=num_items)

    final_item_ids = torch.full(
        (B, final_k),
        fill_value=padding_item_id,
        dtype=torch.long,
        device=ranked_item_ids.device,
    )

    final_scores = torch.full(
        (B, final_k),
        fill_value=padding_score,
        dtype=ranked_scores.dtype,
        device=ranked_scores.device,
    )

    for b in range(B):
        selected_items = []
        selected_scores = []
        included_items = set()
        category_counts = defaultdict(int)
        for j in range(K):
            if len(selected_items) == final_k:
                break
            item_id = int(ranked_item_ids[b, j].item())
            score = ranked_scores[b,j]
            if item_id in included_items:
                continue
            if seen_mask is not None and bool(seen_mask[b,item_id].item()):
                continue
            category_id = int(item_categories[item_id].item())
            if max_per_category is not None and category_counts[category_id] >= max_per_category:
                continue
            selected_items.append(item_id)
            selected_scores.append(score)
            included_items.add(item_id)
            category_counts[category_id] += 1
        num_selected = len(selected_items)
        if num_selected > 0:
            final_item_ids[b, :num_selected] = torch.tensor(
                selected_items, dtype=torch.long, device=ranked_item_ids.device
            )
            final_scores[b, :num_selected] = torch.stack(selected_scores)

    return final_item_ids, final_scores