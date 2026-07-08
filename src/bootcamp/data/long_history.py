"""Utilities for LONGER-style long-history compression.

Day 13 goal:
    Compare raw recent-only history against recent history plus compressed older history.

This file is intentionally pure Python / data-side only.
It does not create model summary tokens yet.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from bootcamp.data.rich_sequence_dataset import DEFAULT_POSITIVE_ACTIONS


@dataclass(frozen=True)
class OlderHistorySummary:
    """Compressed representation of older user behavior."""

    num_events: int
    num_positive_events: int

    dominant_category_id: int
    dominant_brand_id: int
    dominant_price_bucket_id: int
    dominant_action: str

    category_counts: tuple[tuple[int, int], ...]
    brand_counts: tuple[tuple[int, int], ...]
    price_bucket_counts: tuple[tuple[int, int], ...]
    action_counts: tuple[tuple[str, int], ...]

    @property
    def positive_rate(self) -> float:
        return self.num_positive_events / self.num_events


@dataclass(frozen=True)
class HistorySplit:
    """Raw split of a user's history into older and recent parts."""

    older_events: tuple[object, ...]
    recent_events: tuple[object, ...]


@dataclass(frozen=True)
class LongHistoryView:
    """Older compressed summary plus recent raw events."""

    older_summary: OlderHistorySummary | None
    older_events: tuple[object, ...]
    recent_events: tuple[object, ...]


def split_history(
    history_events: Sequence[object],
    *,
    recent_len: int,
    older_max_events: int | None = None,
) -> HistorySplit:
    """Split history into older events and recent raw events.

    Args:
        history_events: Time-ordered events before the candidate event.
        recent_len: Number of most recent raw events to keep.
        older_max_events: Optional cap on older events before compression.
            If provided, keeps the most recent older events.

    Returns:
        HistorySplit with older_events and recent_events.
    """
    if recent_len < 0:
        raise ValueError("recent_len must be >= 0.")
    if older_max_events is not None and older_max_events <= 0:
        raise ValueError("older_max_events must be positive when provided.")

    events = tuple(history_events)

    if recent_len == 0:
        older_events = events
        recent_events: tuple[object, ...] = ()
    else:
        recent_events = events[-recent_len:]
        older_events = events[:-recent_len]

    if older_max_events is not None:
        older_events = older_events[-older_max_events:]

    return HistorySplit(
        older_events=tuple(older_events),
        recent_events=tuple(recent_events),
    )


def build_long_history_view(
    history_events: Sequence[object],
    *,
    items_by_id: Mapping[int, object],
    recent_len: int,
    older_max_events: int | None = None,
    positive_actions: frozenset[str] = DEFAULT_POSITIVE_ACTIONS,
) -> LongHistoryView:
    """Create compressed older-history summary plus recent raw events."""
    split = split_history(
        history_events,
        recent_len=recent_len,
        older_max_events=older_max_events,
    )

    summary = compress_older_history(
        split.older_events,
        items_by_id=items_by_id,
        positive_actions=positive_actions,
    )

    return LongHistoryView(
        older_summary=summary,
        older_events=split.older_events,
        recent_events=split.recent_events,
    )


def compress_older_history(
    older_events: Sequence[object],
    *,
    items_by_id: Mapping[int, object],
    positive_actions: frozenset[str] = DEFAULT_POSITIVE_ACTIONS,
) -> OlderHistorySummary | None:
    """Compress older behavior into count-based summary features.

    This summary is deliberately simple:
    - dominant category
    - dominant brand
    - dominant price bucket
    - dominant action
    - count tables
    - positive action rate

    Empty older history returns None.
    """
    events = tuple(older_events)
    if not events:
        return None

    category_counter: Counter[int] = Counter()
    brand_counter: Counter[int] = Counter()
    price_counter: Counter[int] = Counter()
    action_counter: Counter[str] = Counter()

    num_positive_events = 0

    for event in events:
        item_id = _event_item_id(event)
        action = _event_action(event)

        if item_id not in items_by_id:
            raise ValueError(f"Unknown item_id in older history: {item_id}")

        item = items_by_id[item_id]

        category_id = _item_category_id(item)
        brand_id = _item_brand_id(item)
        price_bucket_id = _item_price_bucket_id(item)

        _validate_positive_id("category_id", category_id)
        _validate_positive_id("brand_id", brand_id)
        _validate_positive_id("price_bucket_id", price_bucket_id)

        category_counter[category_id] += 1
        brand_counter[brand_id] += 1
        price_counter[price_bucket_id] += 1
        action_counter[action] += 1

        if action in positive_actions:
            num_positive_events += 1

    return OlderHistorySummary(
        num_events=len(events),
        num_positive_events=num_positive_events,
        dominant_category_id=_dominant(category_counter),
        dominant_brand_id=_dominant(brand_counter),
        dominant_price_bucket_id=_dominant(price_counter),
        dominant_action=_dominant(action_counter),
        category_counts=_counter_to_sorted_tuple(category_counter),
        brand_counts=_counter_to_sorted_tuple(brand_counter),
        price_bucket_counts=_counter_to_sorted_tuple(price_counter),
        action_counts=_counter_to_sorted_tuple(action_counter),
    )


def _dominant(counter: Counter) -> object:
    """Return most common key, tie-broken deterministically by smaller key."""
    if not counter:
        raise ValueError("Cannot choose dominant value from empty counter.")

    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _counter_to_sorted_tuple(counter: Counter) -> tuple:
    """Convert Counter to deterministic sorted tuple of (key, count)."""
    return tuple(sorted(counter.items(), key=lambda kv: kv[0]))


def _get_field(obj: object, name: str) -> object:
    if isinstance(obj, Mapping):
        if name not in obj:
            raise AttributeError(f"Mapping object is missing key {name!r}.")
        return obj[name]

    if not hasattr(obj, name):
        raise AttributeError(f"Object {obj!r} is missing attribute {name!r}.")

    return getattr(obj, name)


def _event_item_id(event: object) -> int:
    return int(_get_field(event, "item_id"))


def _event_action(event: object) -> str:
    return str(_get_field(event, "action"))


def _item_category_id(item: object) -> int:
    return int(_get_field(item, "category_id"))


def _item_brand_id(item: object) -> int:
    return int(_get_field(item, "brand_id"))


def _item_price_bucket_id(item: object) -> int:
    return int(_get_field(item, "price_bucket_id"))


def _validate_positive_id(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")