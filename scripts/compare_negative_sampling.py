"""Compare random vs impression negatives on small synthetic examples.

Day 9 goal:
    See how different the sampled negatives are before training any model.
"""

from __future__ import annotations

import random

from bootcamp.sampling.negative_sampling import (
    build_pairwise_examples,
    build_pointwise_examples,
    sample_random_negatives,
    sample_impression_negatives,
)


def main() -> None:
    rng = random.Random(0)

    all_item_ids = list(range(1, 21))

    positive_item_id = 5
    user_positive_item_ids = [2, 5, 9]

    impressed_item_ids = [5, 6, 7, 8, 9, 10]
    clicked_or_positive_item_ids = [5, 9]

    random_negatives = sample_random_negatives(
        positive_item_id=positive_item_id,
        all_item_ids=all_item_ids,
        user_positive_item_ids=user_positive_item_ids,
        num_negatives=5,
        rng=rng,
    )

    rng = random.Random(0)

    impression_negatives = sample_impression_negatives(
        positive_item_id=positive_item_id,
        impressed_item_ids=impressed_item_ids,
        clicked_or_positive_item_ids=clicked_or_positive_item_ids,
        num_negatives=3,
        rng=rng,
    )

    print("positive item:", positive_item_id)
    print("user positives:", user_positive_item_ids)
    print("impressed items:", impressed_item_ids)
    print("clicked / positive impressed items:", clicked_or_positive_item_ids)
    print()
    print("random negatives:", random_negatives)
    print("impression negatives:", impression_negatives)
    random_pointwise = build_pointwise_examples(
    user_id=1,
    positive_item_id=positive_item_id,
    negative_item_ids=random_negatives,
)

    impression_pointwise = build_pointwise_examples(
        user_id=1,
        positive_item_id=positive_item_id,
        negative_item_ids=impression_negatives,
    )

    random_pairwise = build_pairwise_examples(
        user_id=1,
        positive_item_id=positive_item_id,
        negative_item_ids=random_negatives,
    )

    impression_pairwise = build_pairwise_examples(
        user_id=1,
        positive_item_id=positive_item_id,
        negative_item_ids=impression_negatives,
    )

    print()
    print("random pointwise examples:")
    for example in random_pointwise:
        print(example)

    print()
    print("impression pointwise examples:")
    for example in impression_pointwise:
        print(example)

    print()
    print("random pairwise examples:")
    for example in random_pairwise:
        print(example)

    print()
    print("impression pairwise examples:")
    for example in impression_pairwise:
        print(example)
if __name__ == "__main__":
    main()