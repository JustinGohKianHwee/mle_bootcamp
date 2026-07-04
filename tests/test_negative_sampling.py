"""Tests for Day 9 negative sampling.

These tests are intentionally small and hand-checkable.
Fill in expected outputs only where deterministic.
"""

from __future__ import annotations

import random

import pytest

from bootcamp.sampling.negative_sampling import (
    PairwiseExample,
    PointwiseExample,
    build_pairwise_examples,
    build_pointwise_examples,
    sample_impression_negatives,
    sample_random_negatives,
)


def test_random_negatives_excludes_positive_item() -> None:
    """The sampled negatives must never include the current positive."""

    rng = random.Random(0)

    negatives = sample_random_negatives(
        positive_item_id=3,
        all_item_ids=[1, 2, 3, 4, 5],
        num_negatives=2,
        rng=rng,
    )

    assert 3 not in negatives
    assert len(negatives) == 2


def test_random_negatives_excludes_user_known_positives() -> None:
    """Known user positives should not be mislabeled as negatives."""

    rng = random.Random(0)

    negatives = sample_random_negatives(
        positive_item_id=3,
        all_item_ids=[1, 2, 3, 4, 5, 6],
        user_positive_item_ids=[2, 3, 5],
        num_negatives=3,
        rng=rng,
    )

    assert set(negatives).isdisjoint({2, 3, 5})
    assert len(negatives) == 3


def test_random_negatives_is_deterministic_with_seed() -> None:
    """Same seed + same inputs should produce same negatives."""

    negatives_a = sample_random_negatives(
        positive_item_id=3,
        all_item_ids=[1, 2, 3, 4, 5, 6],
        num_negatives=2,
        rng=random.Random(42),
    )

    negatives_b = sample_random_negatives(
        positive_item_id=3,
        all_item_ids=[1, 2, 3, 4, 5, 6],
        num_negatives=2,
        rng=random.Random(42),
    )

    assert negatives_a == negatives_b


def test_random_negatives_raises_when_not_enough_candidates_without_replacement() -> None:
    """Without replacement, k cannot exceed valid candidate count."""

    with pytest.raises(ValueError):
        sample_random_negatives(
            positive_item_id=1,
            all_item_ids=[1, 2],
            user_positive_item_ids=[2],
            num_negatives=1,
            rng=random.Random(0),
            allow_replacement=False,
        )


def test_random_negatives_allows_replacement_when_requested() -> None:
    """With replacement, one candidate can be sampled many times."""

    negatives = sample_random_negatives(
        positive_item_id=1,
        all_item_ids=[1, 2],
        num_negatives=3,
        rng=random.Random(0),
        allow_replacement=True,
    )

    assert negatives == [2, 2, 2]


def test_random_negatives_rejects_negative_num_negatives() -> None:
    """num_negatives must be non-negative."""

    with pytest.raises(ValueError):
        sample_random_negatives(
            positive_item_id=1,
            all_item_ids=[1, 2, 3],
            num_negatives=-1,
        )


def test_random_negatives_rejects_positive_not_in_universe() -> None:
    """The positive item should come from the item universe."""

    with pytest.raises(ValueError):
        sample_random_negatives(
            positive_item_id=999,
            all_item_ids=[1, 2, 3],
            num_negatives=1,
        )


def test_impression_negatives_only_from_impressed_items() -> None:
    """Impression negatives must come from shown-but-not-positive items."""

    negatives = sample_impression_negatives(
        positive_item_id=10,
        impressed_item_ids=[10, 11, 12, 13],
        clicked_or_positive_item_ids=[10],
        num_negatives=2,
        rng=random.Random(0),
    )

    assert set(negatives).issubset({11, 12, 13})
    assert 10 not in negatives


def test_impression_negatives_excludes_other_clicked_items() -> None:
    """If multiple items were clicked, do not treat the other clicked items as negatives."""

    negatives = sample_impression_negatives(
        positive_item_id=10,
        impressed_item_ids=[10, 11, 12, 13],
        clicked_or_positive_item_ids=[10, 12],
        num_negatives=2,
        rng=random.Random(0),
    )

    assert 10 not in negatives
    assert 12 not in negatives
    assert set(negatives).issubset({11, 13})


def test_impression_negatives_requires_positive_inside_impressions() -> None:
    """For impression sampling, the positive should be part of the shown slate."""

    with pytest.raises(ValueError):
        sample_impression_negatives(
            positive_item_id=99,
            impressed_item_ids=[10, 11, 12],
            num_negatives=1,
            rng=random.Random(0),
        )


def test_build_pairwise_examples() -> None:
    """One positive with N negatives should produce N pairwise examples."""

    examples = build_pairwise_examples(
        user_id=7,
        positive_item_id=10,
        negative_item_ids=[11, 12, 13],
    )

    assert examples == [
        PairwiseExample(user_id=7, positive_item_id=10, negative_item_id=11),
        PairwiseExample(user_id=7, positive_item_id=10, negative_item_id=12),
        PairwiseExample(user_id=7, positive_item_id=10, negative_item_id=13),
    ]


def test_build_pointwise_examples() -> None:
    """One positive with N negatives should produce 1 + N pointwise examples."""

    examples = build_pointwise_examples(
        user_id=7,
        positive_item_id=10,
        negative_item_ids=[11, 12],
    )

    assert examples == [
        PointwiseExample(user_id=7, item_id=10, label=1),
        PointwiseExample(user_id=7, item_id=11, label=0),
        PointwiseExample(user_id=7, item_id=12, label=0),
    ]


def test_build_examples_reject_positive_inside_negatives() -> None:
    """The same item cannot be both positive and negative."""

    with pytest.raises(ValueError):
        build_pairwise_examples(
            user_id=7,
            positive_item_id=10,
            negative_item_ids=[10, 11],
        )

    with pytest.raises(ValueError):
        build_pointwise_examples(
            user_id=7,
            positive_item_id=10,
            negative_item_ids=[10, 11],
        )