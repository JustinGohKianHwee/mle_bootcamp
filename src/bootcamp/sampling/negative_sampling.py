"""Negative sampling utilities for Day 9.

Goal:
    Build training examples for implicit-feedback recommender systems.

Core distinction:
    - Random negatives:
        Items the user did not interact with, sampled from the whole item universe.

    - Impression negatives:
        Items the user was shown but did not click / purchase.

Important:
    Missing interaction != true negative.
    Impression negatives are usually closer to serving-time ranking because they come from
    items that were actually eligible / exposed to the user.

Manual-first:
    The validation and structure are provided.
    Fill in the TODO sampling logic yourself.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import random


UserID = int
ItemID = int


@dataclass(frozen=True)
class PairwiseExample:
    """One pairwise ranking example.

    Meaning:
        For this user, positive_item_id should score above negative_item_id.

    Used for:
        BPR-style / pairwise ranking objectives.

    Shape concept:
        user_id: scalar
        positive_item_id: scalar
        negative_item_id: scalar
    """

    user_id: UserID
    positive_item_id: ItemID
    negative_item_id: ItemID


@dataclass(frozen=True)
class PointwiseExample:
    """One binary classification / scoring example.

    Meaning:
        label = 1 means positive item.
        label = 0 means sampled negative item.

    Used for:
        BCE / logistic CTR-style objectives.

    Shape concept:
        user_id: scalar
        item_id: scalar
        label: 0 or 1
    """

    user_id: UserID
    item_id: ItemID
    label: int


def _validate_num_negatives(num_negatives: int) -> None:
    """Validate requested number of negatives."""

    if not isinstance(num_negatives, int):
        raise TypeError("num_negatives must be an int")

    if num_negatives < 0:
        raise ValueError("num_negatives must be >= 0")


def _validate_item_ids(name: str, item_ids: Iterable[ItemID]) -> list[ItemID]:
    """Validate and normalize an iterable of item ids.

    Returns:
        A list so downstream code can iterate multiple times.

    Validation:
        - item_ids must not be None
        - item ids must be ints
        - item ids should be non-negative
        - duplicates are allowed at input level but usually normalized later
    """

    if item_ids is None:
        raise ValueError(f"{name} must not be None")

    normalized = list(item_ids)

    for item_id in normalized:
        if not isinstance(item_id, int):
            raise TypeError(f"{name} must contain only int item ids")
        if item_id < 0:
            raise ValueError(f"{name} must contain non-negative item ids")

    return normalized


def _validate_positive_item(
    positive_item_id: ItemID,
    all_item_ids: Sequence[ItemID],
) -> None:
    """Validate the positive item id.

    Important:
        In this repo, item id 0 may be padding in sequence models.
        For sampling, decide whether 0 is a real item or reserved padding.
        Recommended: treat 0 as invalid if your item embeddings use padding_idx=0.
    """

    if not isinstance(positive_item_id, int):
        raise TypeError("positive_item_id must be an int")

    if positive_item_id < 0:
        raise ValueError("positive_item_id must be non-negative")

    if positive_item_id not in set(all_item_ids):
        raise ValueError("positive_item_id must exist in all_item_ids")


def _validate_rng(rng: random.Random | None) -> random.Random:
    """Return a usable RNG.

    Why pass rng explicitly?
        Deterministic tests.
        Reproducible experiments.
    """

    if rng is None:
        return random.Random()

    if not isinstance(rng, random.Random):
        raise TypeError("rng must be random.Random or None")

    return rng


def sample_random_negatives(
    *,
    positive_item_id: ItemID,
    all_item_ids: Sequence[ItemID],
    num_negatives: int,
    user_positive_item_ids: Iterable[ItemID] | None = None,
    exclude_item_ids: Iterable[ItemID] | None = None,
    rng: random.Random | None = None,
    allow_replacement: bool = False,
) -> list[ItemID]:
    """Sample random negatives from the global item universe.

    Args:
        positive_item_id:
            The item that should be treated as positive for this training example.

        all_item_ids:
            Full candidate item universe.

        num_negatives:
            Number of negatives to sample.

        user_positive_item_ids:
            Optional set/list of all items this user has interacted positively with.
            These should usually be excluded to avoid sampling known positives as negatives.

        exclude_item_ids:
            Optional additional items to exclude.
            Example: padding id 0, future positives, already sampled items, etc.

        rng:
            random.Random instance for deterministic sampling.

        allow_replacement:
            If False, returned negatives should be unique.
            If True, duplicates are allowed.

    Returns:
        List of negative item ids.

    Pseudocode:
        1. Validate inputs.
        2. Start candidate pool from all_item_ids.
        3. Build exclusion set:
            - positive_item_id
            - user_positive_item_ids
            - exclude_item_ids
        4. Remove excluded ids from candidate pool.
        5. If num_negatives == 0, return [].
        6. If not allow_replacement:
            - require enough candidates
            - sample k unique candidates
        7. If allow_replacement:
            - require at least one candidate if k > 0
            - sample k times with possible repeats
    """

    _validate_num_negatives(num_negatives)
    all_item_ids = _validate_item_ids("all_item_ids", all_item_ids)
    _validate_positive_item(positive_item_id, all_item_ids)
    rng = _validate_rng(rng)

    if user_positive_item_ids is None:
        user_positive_item_ids = []

    if exclude_item_ids is None:
        exclude_item_ids = []

    user_positive_item_ids = _validate_item_ids(
        "user_positive_item_ids",
        user_positive_item_ids,
    )
    exclude_item_ids = _validate_item_ids("exclude_item_ids", exclude_item_ids)

    exclusion_set = {positive_item_id}
    exclusion_set.update(user_positive_item_ids)
    exclusion_set.update(exclude_item_ids)
    candidate_pool = [item for item in all_item_ids if item not in exclusion_set]
    #
    # Important:
    # - Decide whether to preserve order before sampling.
    # - For deterministic tests, sort candidate_pool before sampling.
    # - Exclude positive_item_id no matter what.
    candidate_pool = sorted(set(candidate_pool))

    if num_negatives == 0:
        return []

    if not candidate_pool and num_negatives > 0:
        raise ValueError("No valid negative candidates available")

    if allow_replacement:
        return [rng.choice(candidate_pool) for _ in range(num_negatives)]
    else:
        if len(candidate_pool) < num_negatives:
            raise ValueError("Not enough valid negative candidates")
        return rng.sample(candidate_pool, k = num_negatives)


def sample_impression_negatives(
    *,
    positive_item_id: ItemID,
    impressed_item_ids: Sequence[ItemID],
    num_negatives: int,
    clicked_or_positive_item_ids: Iterable[ItemID] | None = None,
    rng: random.Random | None = None,
    allow_replacement: bool = False,
) -> list[ItemID]:
    """Sample negatives from impressed-but-not-positive items.

    Args:
        positive_item_id:
            The clicked / purchased / positive item.

        impressed_item_ids:
            Items shown to the user in the same request/session/context.

        num_negatives:
            Number of impression negatives.

        clicked_or_positive_item_ids:
            All items in this impression context that should NOT be treated as negatives.
            Usually includes clicked items, purchased items, add_to_cart items.

        rng:
            random.Random instance for deterministic sampling.

        allow_replacement:
            Whether duplicated negatives are allowed.

    Returns:
        List of impressed-but-not-positive item ids.

    Pseudocode:
        1. Validate inputs.
        2. Build exclusion set:
            - positive_item_id
            - clicked_or_positive_item_ids
        3. Candidate pool = impressed_item_ids - exclusion_set.
        4. If num_negatives == 0, return [].
        5. If no valid impression negatives, raise ValueError.
        6. Sample with or without replacement.
    """

    _validate_num_negatives(num_negatives)
    impressed_item_ids = _validate_item_ids("impressed_item_ids", impressed_item_ids)
    rng = _validate_rng(rng)

    if clicked_or_positive_item_ids is None:
        clicked_or_positive_item_ids = []

    clicked_or_positive_item_ids = _validate_item_ids(
        "clicked_or_positive_item_ids",
        clicked_or_positive_item_ids,
    )

    if positive_item_id not in set(impressed_item_ids):
        raise ValueError("positive_item_id should be inside impressed_item_ids")

    exclusion_set = {positive_item_id}
    exclusion_set.update(clicked_or_positive_item_ids)
    candidate_pool = [item for item in impressed_item_ids if item not in exclusion_set]

    candidate_pool = sorted(set(candidate_pool))

    if num_negatives == 0:
        return []

    if not candidate_pool and num_negatives > 0:
        raise ValueError("No valid negative candidates available")

    if allow_replacement:
        return [rng.choice(candidate_pool) for _ in range(num_negatives)]
    else:
        if len(candidate_pool) < num_negatives:
            raise ValueError("Not enough valid negative candidates")
        return rng.sample(candidate_pool, k = num_negatives)


def build_pairwise_examples(
    *,
    user_id: UserID,
    positive_item_id: ItemID,
    negative_item_ids: Sequence[ItemID],
) -> list[PairwiseExample]:
    """Build pairwise examples from one positive and many negatives.

    Output:
        [
            (user, positive, negative_1),
            (user, positive, negative_2),
            ...
        ]

    Pseudocode:
        1. Validate user_id.
        2. Validate positive_item_id.
        3. Validate negative ids.
        4. Ensure positive is not inside negatives.
        5. Return one PairwiseExample per negative.
    """

    if not isinstance(user_id, int):
        raise TypeError("user_id must be an int")

    if user_id < 0:
        raise ValueError("user_id must be non-negative")

    negative_item_ids = _validate_item_ids("negative_item_ids", negative_item_ids)

    if positive_item_id in set(negative_item_ids):
        raise ValueError("positive_item_id must not appear in negative_item_ids")

    return [
        PairwiseExample(
            user_id = user_id,
            positive_item_id=positive_item_id,
            negative_item_id=negative_item_id
        )
        for negative_item_id in negative_item_ids
    ]


def build_pointwise_examples(
    *,
    user_id: UserID,
    positive_item_id: ItemID,
    negative_item_ids: Sequence[ItemID],
) -> list[PointwiseExample]:
    """Build binary labeled examples from one positive and many negatives.

    Output:
        [
            (user, positive, 1),
            (user, negative_1, 0),
            (user, negative_2, 0),
            ...
        ]

    Pseudocode:
        1. Validate user_id.
        2. Validate positive_item_id.
        3. Validate negative ids.
        4. Ensure positive is not inside negatives.
        5. Create one positive PointwiseExample.
        6. Create one negative PointwiseExample per negative.
    """

    if not isinstance(user_id, int):
        raise TypeError("user_id must be an int")

    if user_id < 0:
        raise ValueError("user_id must be non-negative")

    negative_item_ids = _validate_item_ids("negative_item_ids", negative_item_ids)

    if positive_item_id in set(negative_item_ids):
        raise ValueError("positive_item_id must not appear in negative_item_ids")

    examples = [PointwiseExample(user_id=user_id, item_id=positive_item_id, label=1)]
    examples.extend(PointwiseExample(user_id=user_id,item_id=negative_item_id,label=0) for negative_item_id in negative_item_ids)
    return examples