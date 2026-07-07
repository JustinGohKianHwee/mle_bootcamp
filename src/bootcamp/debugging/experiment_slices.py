"""Utilities for slicing offline recommender backtest results.

Day 10: backtest debugging harness.

The goal is to avoid looking only at global AUC/uAUC/GMV.
A model fork can improve overall metrics while hurting important slices:
- sparse users
- heavy-history users
- new items
- long-tail categories
- high-price products
- impression-negative examples
- exploration candidates
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Iterable
from collections import defaultdict


@dataclass(frozen=True)
class PredictionRow:
    """One scored user-item example from an offline backtest.

    label:
        Binary label for now, usually click/purchase.
    score:
        Model score or predicted probability.
    user_history_length:
        Number of prior user events available before this impression.
    item_age_days:
        Days since item entered catalog.
    negative_source:
        Examples: "random", "impression", "in_batch", None.
    """

    user_id: int
    item_id: int
    label: int
    score: float

    user_history_length: int
    item_age_days: int
    category: str
    price_bucket: str
    negative_source: str | None = None
    is_exploration: bool = False


SliceKeyFn = Callable[[PredictionRow], str]


def history_bucket(row: PredictionRow) -> str:
    """Return a user-history bucket.

    Suggested convention:
    - 0 to 2 events: sparse
    - 3 to 10 events: medium
    - 11+ events: heavy
    """
    if row.user_history_length >= 11:
        return "heavy"
    elif row.user_history_length >= 3:
        return "medium"
    else:
        return "sparse"


def item_age_bucket(row: PredictionRow) -> str:
    """Return an item-age bucket.

    Suggested convention:
    - 0 to 7 days: new
    - 8 to 30 days: recent
    - 31+ days: mature
    """
    if row.item_age_days >= 31:
        return "mature"
    elif row.item_age_days >= 8:
        return "recent"
    else:
        return "new"


def category_bucket(row: PredictionRow) -> str:
    """Return category slice key."""
    return row.category


def price_bucket(row: PredictionRow) -> str:
    """Return price bucket slice key."""
    return row.price_bucket


def negative_source_bucket(row: PredictionRow) -> str:
    """Return negative-source slice key.

    Positive examples may have negative_source=None.
    Keep this explicit rather than silently dropping them.
    """
    if row.negative_source is None:
        return "positive_or_unspecified"
    return row.negative_source


def exploration_bucket(row: PredictionRow) -> str:
    """Return whether the row came from exploration or exploitation."""
    if row.is_exploration:
        return "exploration"
    else:
        return "exploitation"


def group_by_slice(
    rows: Iterable[PredictionRow],
    slice_name: str,
    key_fn: SliceKeyFn,
) -> dict[str, list[PredictionRow]]:
    """Group rows by a named slice.

    Example output keys:
        "history=sparse"
        "history=medium"
        "history=heavy"
    """
    grouped_data = defaultdict(list)

    for row in rows:
        bucket = key_fn(row)
        formatted_key = f"{slice_name}={bucket}"
        grouped_data[formatted_key].append(row)

    return dict(grouped_data)


# Canonical slice registry: name -> key_fn. Single source of truth shared by the
# experiment config (validation) and pipeline (grouping). Torch-free.
SLICE_KEY_FNS: dict[str, SliceKeyFn] = {
    "history": history_bucket,
    "item_age": item_age_bucket,
    "negative_source": negative_source_bucket,
    "category": category_bucket,
    "price": price_bucket,
}

KNOWN_SLICES: tuple[str, ...] = tuple(SLICE_KEY_FNS)