"""Exploration-aware re-ranking for Day 9.

Goal:
    Adjust a ranked candidate list so the final slate can include exploration items.

Why:
    Pure exploitation shows only items the model already believes are best.
    This can create feedback loops:
        - popular items get more exposure
        - new items never get impressions
        - the system stops learning

This module is serving-time logic, not training-time sampling.

Typical use:
    retrieval candidates
        -> ranker scores
        -> exploration/diversity/business re-ranker
        -> final slate
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


ItemID = int
CategoryID = int


@dataclass(frozen=True)
class RankedCandidate:
    """Candidate item before final re-ranking.

    item_id:
        Unique item id.

    base_score:
        Score from retrieval/ranker.
        Higher means the model thinks this item is better.

    category_id:
        Optional category, useful for diversity later.

    exploration_score:
        Optional score for exploration.
        Higher means this item is more worth exploring.
        Examples:
            - new item boost
            - uncertainty score
            - underexposure score
            - freshness score

    is_exploration_candidate:
        Whether this item is eligible for exploration injection.
    """

    item_id: ItemID
    base_score: float
    category_id: CategoryID | None = None
    exploration_score: float = 0.0
    is_exploration_candidate: bool = False


def _validate_k(k: int) -> None:
    """Validate final slate size."""

    if not isinstance(k, int):
        raise TypeError("k must be an int")

    if k < 0:
        raise ValueError("k must be >= 0")


def _validate_item_id(item_id: ItemID, *, name: str = "item_id") -> None:
    """Validate item id."""

    if not isinstance(item_id, int):
        raise TypeError(f"{name} must be an int")

    if item_id < 0:
        raise ValueError(f"{name} must be non-negative")


def _validate_category_id(category_id: CategoryID, *, name: str = "category_id") -> None:
    """Validate category id."""

    if not isinstance(category_id, int):
        raise TypeError(f"{name} must be an int")

    if category_id < 0:
        raise ValueError(f"{name} must be non-negative")


def _validate_score(value: float, *, name: str) -> None:
    """Validate numeric score.

    Allows:
        int
        float

    Rejects:
        non-numeric
        NaN
    """

    if not isinstance(value, int | float):
        raise TypeError(f"{name} must be numeric")

    if value != value:
        raise ValueError(f"{name} must not be NaN")


def _validate_candidates(
    candidates: Sequence[RankedCandidate],
) -> list[RankedCandidate]:
    """Validate ranked candidates.

    Rules:
        - candidates must not be None
        - every row must be RankedCandidate
        - item ids must be unique
        - scores must be numeric and not NaN
        - category id, if present, must be valid
        - is_exploration_candidate must be bool
    """

    if candidates is None:
        raise ValueError("candidates must not be None")

    normalized = list(candidates)
    seen_item_ids: set[ItemID] = set()

    for row in normalized:
        if not isinstance(row, RankedCandidate):
            raise TypeError("candidates must contain only RankedCandidate objects")

        _validate_item_id(row.item_id)

        if row.item_id in seen_item_ids:
            raise ValueError(f"duplicate item_id found: {row.item_id}")

        seen_item_ids.add(row.item_id)

        _validate_score(row.base_score, name="base_score")
        _validate_score(row.exploration_score, name="exploration_score")

        if row.category_id is not None:
            _validate_category_id(row.category_id)

        if not isinstance(row.is_exploration_candidate, bool):
            raise TypeError("is_exploration_candidate must be a bool")

    return normalized


def _validate_exploration_quota(exploration_quota: int) -> None:
    """Validate number of exploration items allowed in final slate.

    Meaning:
        exploration_quota = 0 means pure exploitation.
        exploration_quota = 2 means at most 2 exploration candidates in final top-k.
    """

    if not isinstance(exploration_quota, int):
        raise TypeError("exploration_quota must be an int")

    if exploration_quota < 0:
        raise ValueError("exploration_quota must be >= 0")


def _validate_exclude_item_ids(
    exclude_item_ids: Iterable[ItemID] | None,
) -> set[ItemID]:
    """Validate excluded item ids.

    Used for:
        - items already seen
        - blocked items
        - duplicates from another source
    """

    if exclude_item_ids is None:
        return set()

    excluded = list(exclude_item_ids)

    for item_id in excluded:
        _validate_item_id(item_id, name="exclude_item_ids item")

    return set(excluded)


def rerank_with_exploration(
    *,
    candidates: Sequence[RankedCandidate],
    k: int,
    exploration_quota: int,
    exclude_item_ids: Iterable[ItemID] | None = None,
) -> list[ItemID]:
    """Return a final top-k slate with limited exploration injection.

    Inputs:
        candidates:
            Pre-ranked or score-carrying candidates.

        k:
            Final slate size.

        exploration_quota:
            Max number of exploration candidates allowed in the final slate.

        exclude_item_ids:
            Items to remove before re-ranking.

    Required properties:
        1. Return at most k item ids.
        2. Never return excluded items.
        3. Never return duplicate item ids.
        4. Include at most exploration_quota exploration candidates.
        5. If exploration_quota == 0, behave like pure base_score ranking.
        6. If there are not enough exploration candidates, fill remaining slots with normal candidates.
        7. If there are not enough total candidates, return fewer than k.
        8. Be deterministic on ties.

    Design choices you need to decide:
        - Do exploration items get inserted into fixed slots?
          Example: every 5th position.

        - Or do you blend scores?
          Example: final_score = base_score + alpha * exploration_score.

        - Or do you reserve a quota?
          Example: top k - q exploitation items + top q exploration items, then merge.

    Recommendation for Day 9:
        Use a quota-based strategy because it is easiest to reason about and test.

    Pseudocode, intentionally not too detailed:
        1. Validate all inputs.
        2. Remove excluded candidates.
        3. Split candidates into:
            - exploration-eligible
            - exploitation/default
        4. Pick up to exploration_quota exploration items.
        5. Fill remaining slots with best non-selected candidates.
        6. Return final item ids.
    """

    _validate_k(k)
    _validate_exploration_quota(exploration_quota)
    normalized = _validate_candidates(candidates)
    excluded = _validate_exclude_item_ids(exclude_item_ids)

    if k == 0:
        return []

    if exploration_quota > k:
        raise ValueError("exploration_quota must be <= k")

    available = [
        row for row in normalized
        if row.item_id not in excluded
    ]

        # Pure exploitation path: ignore exploration fields entirely.
    if exploration_quota == 0:
        ranked = sorted(
            available,
            key=lambda row: (-row.base_score, row.item_id),
        )
        return [row.item_id for row in ranked[:k]]

    # Exploration candidates are eligible for the reserved exploration quota.
    exploration_candidates = [
        row for row in available
        if row.is_exploration_candidate
    ]

    # Non-exploration candidates fill the remaining exploitation slots.
    exploitation_candidates = [
        row for row in available
        if not row.is_exploration_candidate
    ]

    # Choose which exploration candidates deserve the limited exploration slots.
    ranked_exploration = sorted(
        exploration_candidates,
        key=lambda row: (-row.exploration_score, -row.base_score, row.item_id),
    )

    selected_exploration = ranked_exploration[:exploration_quota]

    remaining_slots = k - len(selected_exploration)

    ranked_exploitation = sorted(
        exploitation_candidates,
        key=lambda row: (-row.base_score, row.item_id),
    )

    selected_exploitation = ranked_exploitation[:remaining_slots]

    # Exploration controls inclusion.
    # Base score controls final display order.
    final_candidates = selected_exploitation + selected_exploration

    final_ranked = sorted(
        final_candidates,
        key=lambda row: (-row.base_score, row.item_id),
    )

    return [row.item_id for row in final_ranked[:k]]