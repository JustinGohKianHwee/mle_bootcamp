from __future__ import annotations

from dataclasses import dataclass

import pytest

from bootcamp.data.long_history import (
    build_long_history_view,
    compress_older_history,
    split_history,
)


@dataclass(frozen=True)
class DummyItem:
    item_id: int
    category_id: int
    brand_id: int
    price_bucket_id: int


@dataclass(frozen=True)
class DummyInteraction:
    user_id: int
    item_id: int
    action: str
    timestamp: int


def make_item(
    item_id: int,
    category_id: int = 1,
    brand_id: int = 1,
    price_bucket_id: int = 1,
) -> DummyItem:
    return DummyItem(
        item_id=item_id,
        category_id=category_id,
        brand_id=brand_id,
        price_bucket_id=price_bucket_id,
    )


def make_event(
    item_id: int,
    action: str = "impression",
    timestamp: int = 1,
    user_id: int = 1,
) -> DummyInteraction:
    return DummyInteraction(
        user_id=user_id,
        item_id=item_id,
        action=action,
        timestamp=timestamp,
    )


def item_ids(events: tuple[object, ...]) -> list[int]:
    return [event.item_id for event in events]


def make_items_by_id() -> dict[int, DummyItem]:
    return {
        1: make_item(1, category_id=1, brand_id=1, price_bucket_id=1),
        2: make_item(2, category_id=1, brand_id=2, price_bucket_id=2),
        3: make_item(3, category_id=2, brand_id=2, price_bucket_id=2),
        4: make_item(4, category_id=2, brand_id=3, price_bucket_id=1),
        5: make_item(5, category_id=3, brand_id=3, price_bucket_id=2),
        6: make_item(6, category_id=3, brand_id=4, price_bucket_id=1),
        7: make_item(7, category_id=1, brand_id=4, price_bucket_id=2),
        8: make_item(8, category_id=2, brand_id=1, price_bucket_id=1),
    }


def test_split_history_keeps_recent_tail() -> None:
    history = tuple(make_event(item_id=i, timestamp=i) for i in range(1, 11))

    split = split_history(history, recent_len=3)

    assert item_ids(split.older_events) == [1, 2, 3, 4, 5, 6, 7]
    assert item_ids(split.recent_events) == [8, 9, 10]


def test_split_history_recent_len_larger_than_history_keeps_all_recent() -> None:
    history = tuple(make_event(item_id=i, timestamp=i) for i in range(1, 5))

    split = split_history(history, recent_len=10)

    assert item_ids(split.older_events) == []
    assert item_ids(split.recent_events) == [1, 2, 3, 4]


def test_split_history_recent_len_zero_puts_all_events_in_older() -> None:
    history = tuple(make_event(item_id=i, timestamp=i) for i in range(1, 5))

    split = split_history(history, recent_len=0)

    assert item_ids(split.older_events) == [1, 2, 3, 4]
    assert item_ids(split.recent_events) == []


def test_split_history_older_max_events_keeps_most_recent_older_events() -> None:
    history = tuple(make_event(item_id=i, timestamp=i) for i in range(1, 11))

    split = split_history(history, recent_len=3, older_max_events=4)

    # Original:
    # older = [1,2,3,4,5,6,7]
    # recent = [8,9,10]
    # capped older keeps latest 4 older events.
    assert item_ids(split.older_events) == [4, 5, 6, 7]
    assert item_ids(split.recent_events) == [8, 9, 10]


def test_split_history_rejects_negative_recent_len() -> None:
    with pytest.raises(ValueError, match="recent_len"):
        split_history([], recent_len=-1)


def test_split_history_rejects_nonpositive_older_max_events() -> None:
    with pytest.raises(ValueError, match="older_max_events"):
        split_history([], recent_len=1, older_max_events=0)


def test_compress_older_history_returns_none_for_empty_history() -> None:
    summary = compress_older_history(
        [],
        items_by_id=make_items_by_id(),
    )

    assert summary is None


def test_compress_older_history_counts_and_dominant_values() -> None:
    older_events = [
        make_event(1, action="click", timestamp=1),
        make_event(2, action="impression", timestamp=2),
        make_event(1, action="purchase", timestamp=3),
        make_event(3, action="impression", timestamp=4),
    ]

    summary = compress_older_history(
        older_events,
        items_by_id=make_items_by_id(),
    )

    assert summary is not None

    assert summary.num_events == 4
    assert summary.num_positive_events == 2
    assert summary.positive_rate == pytest.approx(0.5)

    # category counts:
    # item 1 -> cat 1, appears twice
    # item 2 -> cat 1, appears once
    # item 3 -> cat 2, appears once
    assert summary.dominant_category_id == 1
    assert summary.category_counts == ((1, 3), (2, 1))

    # brand counts:
    # item 1 -> brand 1, appears twice
    # item 2 -> brand 2, appears once
    # item 3 -> brand 2, appears once
    # brand 1 and 2 tie at 2, lower ID wins.
    assert summary.dominant_brand_id == 1
    assert summary.brand_counts == ((1, 2), (2, 2))

    # price counts:
    # item 1 -> price 1, appears twice
    # item 2 -> price 2, appears once
    # item 3 -> price 2, appears once
    # price 1 and 2 tie at 2, lower ID wins.
    assert summary.dominant_price_bucket_id == 1
    assert summary.price_bucket_counts == ((1, 2), (2, 2))

    assert summary.dominant_action == "impression"
    assert summary.action_counts == (
        ("click", 1),
        ("impression", 2),
        ("purchase", 1),
    )


def test_compress_older_history_tie_breaks_lower_numeric_id() -> None:
    older_events = [
        make_event(1, action="click", timestamp=1),  # category 1
        make_event(3, action="click", timestamp=2),  # category 2
    ]

    summary = compress_older_history(
        older_events,
        items_by_id=make_items_by_id(),
    )

    assert summary is not None
    assert summary.category_counts == ((1, 1), (2, 1))
    assert summary.dominant_category_id == 1


def test_compress_older_history_raises_for_unknown_item() -> None:
    older_events = [
        make_event(999, action="click", timestamp=1),
    ]

    with pytest.raises(ValueError, match="Unknown item_id"):
        compress_older_history(
            older_events,
            items_by_id=make_items_by_id(),
        )


def test_compress_older_history_rejects_invalid_item_metadata() -> None:
    items_by_id = {
        1: make_item(1, category_id=0, brand_id=1, price_bucket_id=1),
    }
    older_events = [
        make_event(1, action="click", timestamp=1),
    ]

    with pytest.raises(ValueError, match="category_id"):
        compress_older_history(
            older_events,
            items_by_id=items_by_id,
        )


def test_build_long_history_view_splits_and_compresses_older_history() -> None:
    history = tuple(
        make_event(item_id=((i - 1) % 8) + 1, timestamp=i)
        for i in range(1, 9)
    )

    view = build_long_history_view(
        history,
        items_by_id=make_items_by_id(),
        recent_len=3,
        older_max_events=4,
    )

    # Full history: 1 2 3 4 5 6 7 8
    # recent_len=3 -> recent: 6 7 8
    # older before cap: 1 2 3 4 5
    # older_max_events=4 -> older: 2 3 4 5
    assert item_ids(view.older_events) == [2, 3, 4, 5]
    assert item_ids(view.recent_events) == [6, 7, 8]

    assert view.older_summary is not None
    assert view.older_summary.num_events == 4