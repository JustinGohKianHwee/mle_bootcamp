from __future__ import annotations

from collections import Counter

from bootcamp.debugging.experiment_slices import (
    PredictionRow,
    category_bucket,
    exploration_bucket,
    group_by_slice,
    history_bucket,
    item_age_bucket,
    negative_source_bucket,
    price_bucket,
)


def make_row(
    *,
    user_id: int = 1,
    item_id: int = 10,
    label: int = 1,
    score: float = 0.8,
    user_history_length: int = 5,
    item_age_days: int = 10,
    category: str = "beauty",
    price_bucket_value: str = "low",
    negative_source: str | None = None,
    is_exploration: bool = False,
) -> PredictionRow:
    return PredictionRow(
        user_id=user_id,
        item_id=item_id,
        label=label,
        score=score,
        user_history_length=user_history_length,
        item_age_days=item_age_days,
        category=category,
        price_bucket=price_bucket_value,
        negative_source=negative_source,
        is_exploration=is_exploration,
    )


def test_history_bucket_boundaries() -> None:
    assert history_bucket(make_row(user_history_length=0)) == "sparse"
    assert history_bucket(make_row(user_history_length=2)) == "sparse"

    assert history_bucket(make_row(user_history_length=3)) == "medium"
    assert history_bucket(make_row(user_history_length=10)) == "medium"

    assert history_bucket(make_row(user_history_length=11)) == "heavy"
    assert history_bucket(make_row(user_history_length=100)) == "heavy"


def test_item_age_bucket_boundaries() -> None:
    assert item_age_bucket(make_row(item_age_days=0)) == "new"
    assert item_age_bucket(make_row(item_age_days=7)) == "new"

    assert item_age_bucket(make_row(item_age_days=8)) == "recent"
    assert item_age_bucket(make_row(item_age_days=30)) == "recent"

    assert item_age_bucket(make_row(item_age_days=31)) == "mature"
    assert item_age_bucket(make_row(item_age_days=365)) == "mature"


def test_category_bucket_returns_category() -> None:
    row = make_row(category="electronics")
    assert category_bucket(row) == "electronics"


def test_price_bucket_returns_price_bucket() -> None:
    row = make_row(price_bucket_value="high")
    assert price_bucket(row) == "high"


def test_negative_source_none_becomes_explicit_bucket() -> None:
    row = make_row(negative_source=None)
    assert negative_source_bucket(row) == "positive_or_unspecified"


def test_negative_source_bucket_returns_source_when_present() -> None:
    assert negative_source_bucket(make_row(negative_source="random")) == "random"
    assert negative_source_bucket(make_row(negative_source="impression")) == "impression"
    assert negative_source_bucket(make_row(negative_source="in_batch")) == "in_batch"


def test_exploration_bucket() -> None:
    assert exploration_bucket(make_row(is_exploration=True)) == "exploration"
    assert exploration_bucket(make_row(is_exploration=False)) == "exploitation"


def test_group_by_slice_includes_slice_prefix_in_keys() -> None:
    rows = [
        make_row(user_id=1, user_history_length=1),
        make_row(user_id=2, user_history_length=5),
        make_row(user_id=3, user_history_length=20),
    ]

    grouped = group_by_slice(rows, "history", history_bucket)

    assert set(grouped) == {
        "history=sparse",
        "history=medium",
        "history=heavy",
    }


def test_group_by_slice_groups_rows_into_expected_buckets() -> None:
    sparse_row = make_row(user_id=1, user_history_length=1)
    medium_row = make_row(user_id=2, user_history_length=5)
    heavy_row = make_row(user_id=3, user_history_length=20)

    grouped = group_by_slice(
        [sparse_row, medium_row, heavy_row],
        "history",
        history_bucket,
    )

    assert grouped["history=sparse"] == [sparse_row]
    assert grouped["history=medium"] == [medium_row]
    assert grouped["history=heavy"] == [heavy_row]


def test_group_by_slice_preserves_all_rows_exactly_once() -> None:
    rows = [
        make_row(user_id=1, user_history_length=1),
        make_row(user_id=2, user_history_length=2),
        make_row(user_id=3, user_history_length=5),
        make_row(user_id=4, user_history_length=10),
        make_row(user_id=5, user_history_length=11),
        make_row(user_id=6, user_history_length=100),
    ]

    grouped = group_by_slice(rows, "history", history_bucket)
    flattened = [row for bucket_rows in grouped.values() for row in bucket_rows]

    assert len(flattened) == len(rows)
    assert Counter(id(row) for row in flattened) == Counter(id(row) for row in rows)