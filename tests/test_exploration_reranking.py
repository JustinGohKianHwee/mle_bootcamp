"""Tests for Day 9 exploration-aware re-ranking."""

from __future__ import annotations

import pytest

from bootcamp.reranking.exploration import (
    RankedCandidate,
    rerank_with_exploration,
)


def test_rerank_returns_at_most_k_items() -> None:
    candidates = [
        RankedCandidate(item_id=1, base_score=0.9),
        RankedCandidate(item_id=2, base_score=0.8),
        RankedCandidate(item_id=3, base_score=0.7),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=2,
        exploration_quota=0,
    )

    assert len(result) <= 2


def test_rerank_with_zero_exploration_behaves_like_base_ranking() -> None:
    """With quota 0, exploration fields should not matter."""

    candidates = [
        RankedCandidate(
            item_id=1,
            base_score=0.5,
            exploration_score=10.0,
            is_exploration_candidate=True,
        ),
        RankedCandidate(item_id=2, base_score=0.9),
        RankedCandidate(item_id=3, base_score=0.7),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=3,
        exploration_quota=0,
    )

    assert result == [2, 3, 1]


def test_rerank_respects_exploration_quota() -> None:
    """Final slate should contain at most exploration_quota exploration items."""

    candidates = [
        RankedCandidate(item_id=1, base_score=0.9),
        RankedCandidate(item_id=2, base_score=0.8),
        RankedCandidate(
            item_id=3,
            base_score=0.1,
            exploration_score=0.9,
            is_exploration_candidate=True,
        ),
        RankedCandidate(
            item_id=4,
            base_score=0.2,
            exploration_score=0.8,
            is_exploration_candidate=True,
        ),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=3,
        exploration_quota=1,
    )

    exploration_ids = {3, 4}
    num_exploration = sum(item_id in exploration_ids for item_id in result)

    assert len(result) == 3
    assert num_exploration <= 1


def test_exploration_score_decides_which_exploration_item_is_included() -> None:
    """Among exploration candidates, exploration_score chooses the reserved item."""

    candidates = [
        RankedCandidate(item_id=1, base_score=0.95),
        RankedCandidate(item_id=2, base_score=0.90),
        RankedCandidate(
            item_id=3,
            base_score=0.80,
            exploration_score=0.20,
            is_exploration_candidate=True,
        ),
        RankedCandidate(
            item_id=4,
            base_score=0.70,
            exploration_score=0.99,
            is_exploration_candidate=True,
        ),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=3,
        exploration_quota=1,
    )

    assert 4 in result
    assert 3 not in result


def test_final_order_uses_base_score_after_exploration_inclusion() -> None:
    """A high-base-score exploration item should not be pushed to the end."""

    candidates = [
        RankedCandidate(item_id=1, base_score=0.95),
        RankedCandidate(item_id=2, base_score=0.90),
        RankedCandidate(
            item_id=3,
            base_score=0.99,
            exploration_score=0.99,
            is_exploration_candidate=True,
        ),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=3,
        exploration_quota=1,
    )

    assert result == [3, 1, 2]


def test_unselected_exploration_candidates_do_not_leak_into_slate() -> None:
    """Exploration candidates not selected by quota should not fill exploitation slots."""

    candidates = [
        RankedCandidate(item_id=1, base_score=0.95),
        RankedCandidate(
            item_id=2,
            base_score=0.99,
            exploration_score=0.10,
            is_exploration_candidate=True,
        ),
        RankedCandidate(
            item_id=3,
            base_score=0.10,
            exploration_score=0.99,
            is_exploration_candidate=True,
        ),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=2,
        exploration_quota=1,
    )

    assert result == [1, 3]
    assert 2 not in result


def test_rerank_excludes_items() -> None:
    candidates = [
        RankedCandidate(item_id=1, base_score=0.9),
        RankedCandidate(item_id=2, base_score=0.8),
        RankedCandidate(item_id=3, base_score=0.7),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=3,
        exploration_quota=0,
        exclude_item_ids=[1],
    )

    assert result == [2, 3]
    assert 1 not in result


def test_rerank_returns_unique_items() -> None:
    candidates = [
        RankedCandidate(item_id=1, base_score=0.9),
        RankedCandidate(
            item_id=2,
            base_score=0.8,
            exploration_score=1.0,
            is_exploration_candidate=True,
        ),
        RankedCandidate(item_id=3, base_score=0.7),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=3,
        exploration_quota=1,
    )

    assert len(result) == len(set(result))


def test_rerank_returns_fewer_than_k_when_not_enough_candidates() -> None:
    candidates = [
        RankedCandidate(item_id=1, base_score=0.9),
        RankedCandidate(item_id=2, base_score=0.8),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=5,
        exploration_quota=0,
    )

    assert result == [1, 2]


def test_rerank_is_deterministic_on_base_score_ties() -> None:
    candidates = [
        RankedCandidate(item_id=3, base_score=0.8),
        RankedCandidate(item_id=1, base_score=0.8),
        RankedCandidate(item_id=2, base_score=0.8),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=3,
        exploration_quota=0,
    )

    assert result == [1, 2, 3]


def test_rerank_is_deterministic_on_exploration_score_ties() -> None:
    candidates = [
        RankedCandidate(item_id=1, base_score=0.9),
        RankedCandidate(
            item_id=3,
            base_score=0.5,
            exploration_score=1.0,
            is_exploration_candidate=True,
        ),
        RankedCandidate(
            item_id=2,
            base_score=0.7,
            exploration_score=1.0,
            is_exploration_candidate=True,
        ),
    ]

    result = rerank_with_exploration(
        candidates=candidates,
        k=2,
        exploration_quota=1,
    )

    # Item 2 wins the exploration slot because exploration_score ties,
    # then higher base_score breaks the tie.
    assert result == [1, 2]


def test_rerank_rejects_duplicate_candidate_ids() -> None:
    candidates = [
        RankedCandidate(item_id=1, base_score=0.9),
        RankedCandidate(item_id=1, base_score=0.8),
    ]

    with pytest.raises(ValueError):
        rerank_with_exploration(
            candidates=candidates,
            k=2,
            exploration_quota=0,
        )


def test_rerank_rejects_exploration_quota_greater_than_k() -> None:
    candidates = [
        RankedCandidate(item_id=1, base_score=0.9),
    ]

    with pytest.raises(ValueError):
        rerank_with_exploration(
            candidates=candidates,
            k=1,
            exploration_quota=2,
        )


def test_rerank_rejects_negative_k() -> None:
    with pytest.raises(ValueError):
        rerank_with_exploration(
            candidates=[],
            k=-1,
            exploration_quota=0,
        )


def test_rerank_rejects_negative_exploration_quota() -> None:
    with pytest.raises(ValueError):
        rerank_with_exploration(
            candidates=[],
            k=1,
            exploration_quota=-1,
        )


def test_rerank_rejects_nan_base_score() -> None:
    candidates = [
        RankedCandidate(item_id=1, base_score=float("nan")),
    ]

    with pytest.raises(ValueError):
        rerank_with_exploration(
            candidates=candidates,
            k=1,
            exploration_quota=0,
        )


def test_rerank_rejects_nan_exploration_score() -> None:
    candidates = [
        RankedCandidate(
            item_id=1,
            base_score=0.9,
            exploration_score=float("nan"),
            is_exploration_candidate=True,
        ),
    ]

    with pytest.raises(ValueError):
        rerank_with_exploration(
            candidates=candidates,
            k=1,
            exploration_quota=1,
        )