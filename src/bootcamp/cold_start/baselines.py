"""Cold-start fallback baselines for Day 9.

Goal:
    Provide reasonable recommendations when personalization is weak or unavailable.

Cold-start examples:
    - new user with no behavior history
    - user has too few interactions
    - new item has no learned embedding quality yet
    - sequence model cannot build a meaningful user representation

These are simple deterministic baselines, not learned models.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


ItemID = int
CategoryID = int


@dataclass(frozen=True)
class ItemStats:
    """Aggregated item-level stats.

    item_id:
        Unique item id.

    category_id:
        Optional category id. None means unknown category.

    click_count:
        Number of clicks.

    purchase_count:
        Number of purchases.

    impression_count:
        Number of impressions.

    recency_score:
        Optional freshness / trending score.
        Higher means more recent / trending.
    """

    item_id: ItemID
    category_id: CategoryID | None = None
    click_count: int = 0
    purchase_count: int = 0
    impression_count: int = 0
    recency_score: float = 0.0


def _validate_k(k: int) -> None:
    """Validate top-k request."""

    if not isinstance(k, int):
        raise TypeError("k must be an int")

    if k < 0:
        raise ValueError("k must be >= 0")


def _validate_item_id(item_id: ItemID, *, name: str = "item_id") -> None:
    """Validate one item id."""

    if not isinstance(item_id, int):
        raise TypeError(f"{name} must be an int")

    if item_id < 0:
        raise ValueError(f"{name} must be non-negative")


def _validate_category_id(category_id: CategoryID, *, name: str = "category_id") -> None:
    """Validate one category id."""

    if not isinstance(category_id, int):
        raise TypeError(f"{name} must be an int")

    if category_id < 0:
        raise ValueError(f"{name} must be non-negative")


def _validate_count(value: int, *, name: str) -> None:
    """Validate a non-negative integer count."""

    if not isinstance(value, int):
        raise TypeError(f"{name} must be an int")

    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _validate_recency_score(value: float, *, name: str = "recency_score") -> None:
    """Validate recency / trending score."""

    if not isinstance(value, int | float):
        raise TypeError(f"{name} must be numeric")

    # Reject NaN without importing math.
    if value != value:
        raise ValueError(f"{name} must not be NaN")


def _validate_item_stats(item_stats: Sequence[ItemStats]) -> list[ItemStats]:
    """Validate and normalize item stats.

    Returns:
        A list so downstream code can iterate multiple times.

    Validation:
        - item_stats must not be None
        - every row must be ItemStats
        - item ids must be non-negative ints
        - category ids, if present, must be non-negative ints
        - counts must be non-negative ints
        - recency_score must be numeric and not NaN
        - duplicate item ids are rejected
    """

    if item_stats is None:
        raise ValueError("item_stats must not be None")

    stats = list(item_stats)
    seen_item_ids: set[ItemID] = set()

    for row in stats:
        if not isinstance(row, ItemStats):
            raise TypeError("item_stats must contain only ItemStats objects")

        _validate_item_id(row.item_id)

        if row.item_id in seen_item_ids:
            raise ValueError(f"duplicate item_id found: {row.item_id}")

        seen_item_ids.add(row.item_id)

        if row.category_id is not None:
            _validate_category_id(row.category_id)

        _validate_count(row.click_count, name="click_count")
        _validate_count(row.purchase_count, name="purchase_count")
        _validate_count(row.impression_count, name="impression_count")
        _validate_recency_score(row.recency_score)

    return stats


def _validate_exclude_item_ids(
    exclude_item_ids: Iterable[ItemID] | None,
) -> set[ItemID]:
    """Validate and normalize excluded item ids.

    Returns:
        A set for fast membership checks.

    None means:
        No excluded items.
    """

    if exclude_item_ids is None:
        return set()

    excluded = list(exclude_item_ids)

    for item_id in excluded:
        _validate_item_id(item_id, name="exclude_item_ids item")

    return set(excluded)


def _filter_excluded_items(
    *,
    item_stats: Sequence[ItemStats],
    exclude_item_ids: set[ItemID],
) -> list[ItemStats]:
    """Remove excluded items from item stats."""

    return [row for row in item_stats if row.item_id not in exclude_item_ids]


def popularity_score(stats: ItemStats) -> float:
    """Compute a simple popularity score.

    Suggested formula:
        score = click_count + 3 * purchase_count

    Why purchase has higher weight:
        Purchase is usually stronger intent than click.

    Pseudocode:
        1. Validate stats is ItemStats.
        2. Return weighted sum of positive actions.
    """

    if not isinstance(stats, ItemStats):
        raise TypeError("stats must be an ItemStats object")

    # Reuse full row validation by wrapping in a one-item list.
    _validate_item_stats([stats])

    return stats.click_count + 3 * stats.purchase_count


def recommend_popular_items(
    *,
    item_stats: Sequence[ItemStats],
    k: int,
    exclude_item_ids: Iterable[ItemID] | None = None,
) -> list[ItemID]:
    """Recommend globally popular items.

    Used for:
        New users with no behavior history.

    Pseudocode:
        1. Validate k.
        2. Validate item_stats.
        3. Validate exclude_item_ids.
        4. Remove excluded items.
        5. Sort by:
            - popularity_score descending
            - item_id ascending as deterministic tie-breaker
        6. Return top-k item ids.
    """

    _validate_k(k)
    stats = _validate_item_stats(item_stats)
    excluded = _validate_exclude_item_ids(exclude_item_ids)
    candidates = _filter_excluded_items(
        item_stats=stats,
        exclude_item_ids=excluded,
    )

    if k == 0:
        return []

    ranked = sorted(
        candidates,
        key=lambda row: (-popularity_score(row), row.item_id),
    )
    return [row.item_id for row in ranked[:k]]


def recommend_category_popular_items(
    *,
    item_stats: Sequence[ItemStats],
    category_id: CategoryID,
    k: int,
    exclude_item_ids: Iterable[ItemID] | None = None,
) -> list[ItemID]:
    """Recommend popular items within a category.

    Used for:
        Users with weak but partial preference signal.
        Example: user clicked shoes once, so fallback to popular shoes.

    Pseudocode:
        1. Validate k.
        2. Validate category_id.
        3. Validate item_stats.
        4. Validate exclude_item_ids.
        5. Keep only items with matching category_id.
        6. Remove excluded items.
        7. Sort by:
            - popularity_score descending
            - item_id ascending as deterministic tie-breaker
        8. Return top-k item ids.
    """

    _validate_k(k)
    _validate_category_id(category_id)
    stats = _validate_item_stats(item_stats)
    excluded = _validate_exclude_item_ids(exclude_item_ids)

    category_candidates = [
        row for row in stats
        if row.category_id == category_id
    ]

    candidates = _filter_excluded_items(
        item_stats=category_candidates,
        exclude_item_ids=excluded,
    )

    if k == 0:
        return []
    
    ranked = sorted(
        candidates,
        key=lambda row: (-popularity_score(row), row.item_id),
    )
    return [row.item_id for row in ranked[:k]]


def recommend_trending_items(
    *,
    item_stats: Sequence[ItemStats],
    k: int,
    exclude_item_ids: Iterable[ItemID] | None = None,
) -> list[ItemID]:
    """Recommend trending / fresh items.

    Used for:
        Exploration and freshness.

    Pseudocode:
        1. Validate k.
        2. Validate item_stats.
        3. Validate exclude_item_ids.
        4. Remove excluded items.
        5. Sort by:
            - recency_score descending
            - popularity_score descending
            - item_id ascending
        6. Return top-k item ids.
    """

    _validate_k(k)
    stats = _validate_item_stats(item_stats)
    excluded = _validate_exclude_item_ids(exclude_item_ids)
    candidates = _filter_excluded_items(
        item_stats=stats,
        exclude_item_ids=excluded,
    )

    if k == 0:
        return []

    ranked = sorted(
        candidates,
        key=lambda row: (-row.recency_score, -popularity_score(row), row.item_id),
    )
    return [row.item_id for row in ranked[:k]]