"""Tests for Day 9 cold-start fallback baselines."""

from __future__ import annotations

import pytest

from bootcamp.cold_start.baselines import (
    ItemStats,
    popularity_score,
    recommend_category_popular_items,
    recommend_popular_items,
    recommend_trending_items,
)


def test_popularity_score_weights_purchase_more_than_click() -> None:
    click_heavy = ItemStats(item_id=1, click_count=10, purchase_count=0)
    purchase_heavy = ItemStats(item_id=2, click_count=0, purchase_count=4)

    assert popularity_score(purchase_heavy) > popularity_score(click_heavy)


def test_recommend_popular_items_returns_top_k() -> None:
    item_stats = [
        ItemStats(item_id=1, click_count=1, purchase_count=0),
        ItemStats(item_id=2, click_count=5, purchase_count=0),
        ItemStats(item_id=3, click_count=0, purchase_count=3),
    ]

    result = recommend_popular_items(item_stats=item_stats, k=2)

    assert result == [3, 2]


def test_recommend_popular_items_excludes_items() -> None:
    item_stats = [
        ItemStats(item_id=1, click_count=10),
        ItemStats(item_id=2, click_count=5),
        ItemStats(item_id=3, click_count=1),
    ]

    result = recommend_popular_items(
        item_stats=item_stats,
        k=2,
        exclude_item_ids=[1],
    )

    assert result == [2, 3]


def test_recommend_category_popular_items_filters_category() -> None:
    item_stats = [
        ItemStats(item_id=1, category_id=10, click_count=10),
        ItemStats(item_id=2, category_id=20, click_count=100),
        ItemStats(item_id=3, category_id=10, click_count=5),
    ]

    result = recommend_category_popular_items(
        item_stats=item_stats,
        category_id=10,
        k=2,
    )

    assert result == [1, 3]


def test_recommend_trending_items_prefers_recency_score() -> None:
    item_stats = [
        ItemStats(item_id=1, click_count=100, recency_score=0.1),
        ItemStats(item_id=2, click_count=1, recency_score=0.9),
        ItemStats(item_id=3, click_count=10, recency_score=0.5),
    ]

    result = recommend_trending_items(item_stats=item_stats, k=2)

    assert result == [2, 3]


def test_recommendations_are_deterministic_on_ties() -> None:
    item_stats = [
        ItemStats(item_id=3, click_count=5),
        ItemStats(item_id=1, click_count=5),
        ItemStats(item_id=2, click_count=5),
    ]

    result = recommend_popular_items(item_stats=item_stats, k=3)

    assert result == [1, 2, 3]


def test_recommend_popular_items_rejects_negative_k() -> None:
    with pytest.raises(ValueError):
        recommend_popular_items(item_stats=[], k=-1)