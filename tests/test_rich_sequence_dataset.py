from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from torch.utils.data import DataLoader

from bootcamp.data.rich_sequence_dataset import (
    DEFAULT_PAD_ID,
    RichBehaviorSequenceDataset,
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
    user_id: int,
    item_id: int,
    action: str,
    timestamp: int,
) -> DummyInteraction:
    return DummyInteraction(
        user_id=user_id,
        item_id=item_id,
        action=action,
        timestamp=timestamp,
    )


def make_items_by_id(n: int = 10) -> dict[int, DummyItem]:
    return {
        item_id: make_item(
            item_id=item_id,
            category_id=(item_id % 3) + 1,
            brand_id=(item_id % 4) + 1,
            price_bucket_id=(item_id % 2) + 1,
        )
        for item_id in range(1, n + 1)
    }


def test_dataset_rejects_non_positive_max_seq_len() -> None:
    with pytest.raises(ValueError, match="max_seq_len"):
        RichBehaviorSequenceDataset(
            interactions=[],
            items_by_id=make_items_by_id(),
            max_seq_len=0,
        )


def test_dataset_rejects_negative_min_history_len() -> None:
    with pytest.raises(ValueError, match="min_history_len"):
        RichBehaviorSequenceDataset(
            interactions=[],
            items_by_id=make_items_by_id(),
            max_seq_len=4,
            min_history_len=-1,
        )


def test_dataset_rejects_empty_items_by_id() -> None:
    with pytest.raises(ValueError, match="items_by_id"):
        RichBehaviorSequenceDataset(
            interactions=[],
            items_by_id={},
            max_seq_len=4,
        )


def test_dataset_rejects_pad_item_id_in_items_by_id() -> None:
    items_by_id = make_items_by_id()
    items_by_id[DEFAULT_PAD_ID] = make_item(item_id=DEFAULT_PAD_ID)

    with pytest.raises(ValueError, match="PAD"):
        RichBehaviorSequenceDataset(
            interactions=[],
            items_by_id=items_by_id,
            max_seq_len=4,
        )


def test_dataset_rejects_custom_pad_item_id_in_items_by_id() -> None:
    custom_pad_id = 99
    items_by_id = make_items_by_id()
    items_by_id[custom_pad_id] = make_item(item_id=custom_pad_id)

    with pytest.raises(ValueError, match="PAD"):
        RichBehaviorSequenceDataset(
            interactions=[],
            items_by_id=items_by_id,
            max_seq_len=4,
            pad_id=custom_pad_id,
        )


def test_dataset_rejects_unknown_positive_action() -> None:
    with pytest.raises(ValueError, match="Unknown positive actions"):
        RichBehaviorSequenceDataset(
            interactions=[],
            items_by_id=make_items_by_id(),
            max_seq_len=4,
            positive_actions={"click", "weird_action"},
        )


def test_build_examples_skips_events_without_enough_history() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, "click", 2),
        make_event(1, 3, "purchase", 3),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    # Candidate timestamps should be 2 and 3.
    # Timestamp 1 has no prior history, so it is skipped.
    candidate_timestamps = [
        dataset._event_timestamp(ex.candidate_event) for ex in dataset.examples
    ]

    assert candidate_timestamps == [2, 3]


def test_examples_are_sorted_by_user_then_timestamp() -> None:
    interactions = [
        make_event(2, 4, "click", 2),
        make_event(1, 2, "click", 2),
        make_event(1, 1, "impression", 1),
        make_event(2, 3, "impression", 1),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    candidate_pairs = [
        (
            dataset._event_user_id(ex.candidate_event),
            dataset._event_timestamp(ex.candidate_event),
        )
        for ex in dataset.examples
    ]

    assert candidate_pairs == [(1, 2), (2, 2)]


def test_rich_sequence_example_has_expected_keys() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, "click", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    out = dataset[0]

    assert set(out) == {
        "item_ids",
        "action_ids",
        "category_ids",
        "brand_ids",
        "price_bucket_ids",
        "attention_mask",
        "candidate_item_id",
        "label",
    }


def test_all_sequence_fields_have_shape_T() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, "click", 2),
        make_event(1, 3, "purchase", 3),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=5,
        min_history_len=1,
    )

    out = dataset[0]

    for key in [
        "item_ids",
        "action_ids",
        "category_ids",
        "brand_ids",
        "price_bucket_ids",
        "attention_mask",
    ]:
        assert out[key].shape == (5,)

    assert out["candidate_item_id"].shape == ()
    assert out["label"].shape == ()


def test_dataloader_batches_have_shape_B_T() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, "click", 2),
        make_event(1, 3, "purchase", 3),
        make_event(2, 4, "impression", 1),
        make_event(2, 5, "click", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    batch = next(iter(loader))

    assert batch["item_ids"].shape == (2, 4)
    assert batch["action_ids"].shape == (2, 4)
    assert batch["category_ids"].shape == (2, 4)
    assert batch["brand_ids"].shape == (2, 4)
    assert batch["price_bucket_ids"].shape == (2, 4)
    assert batch["attention_mask"].shape == (2, 4)
    assert batch["candidate_item_id"].shape == (2,)
    assert batch["label"].shape == (2,)


def test_padding_fields_align_with_attention_mask() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, "click", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    out = dataset[0]
    mask = out["attention_mask"]

    assert torch.equal(mask, torch.tensor([0, 0, 0, 1]))

    for key in [
        "item_ids",
        "action_ids",
        "category_ids",
        "brand_ids",
        "price_bucket_ids",
    ]:
        assert torch.all(out[key][mask == 0] == dataset.pad_id)
        assert torch.all(out[key][mask == 1] > 0)


def test_custom_pad_id_is_used_for_all_padded_feature_fields() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, "click", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
        pad_id=99,
    )

    out = dataset[0]
    mask = out["attention_mask"]

    assert torch.equal(mask, torch.tensor([0, 0, 0, 1]))

    for key in [
        "item_ids",
        "action_ids",
        "category_ids",
        "brand_ids",
        "price_bucket_ids",
    ]:
        assert torch.all(out[key][mask == 0] == 99)
        assert torch.all(out[key][mask == 1] != 99)


def test_candidate_event_timestamp_is_strictly_after_history() -> None:
    interactions = [
        make_event(1, 1, "impression", 10),
        make_event(1, 2, "click", 20),
        make_event(1, 3, "purchase", 30),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=5,
        min_history_len=1,
    )

    for ex in dataset.examples:
        candidate_ts = dataset._event_timestamp(ex.candidate_event)
        assert all(
            dataset._event_timestamp(event) < candidate_ts
            for event in ex.history_events
        )


def test_repeated_candidate_item_in_history_is_allowed() -> None:
    interactions = [
        make_event(1, 2, "click", 1),
        make_event(1, 2, "purchase", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    out = dataset[0]

    # This is allowed: same item appeared before.
    # Leakage is about event time/order, not repeated item_id.
    assert out["candidate_item_id"].item() == 2
    assert 2 in out["item_ids"].tolist()


@pytest.mark.parametrize(
    ("action", "expected_label"),
    [
        ("impression", 0.0),
        ("click", 1.0),
        ("add_to_cart", 1.0),
        ("purchase", 1.0),
    ],
)
def test_label_mapping(action: str, expected_label: float) -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, action, 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    out = dataset[0]

    assert out["label"].item() == expected_label


def test_truncation_keeps_most_recent_history() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, "click", 2),
        make_event(1, 3, "click", 3),
        make_event(1, 4, "click", 4),
        make_event(1, 5, "purchase", 5),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=3,
        min_history_len=1,
    )

    index = None
    for i, ex in enumerate(dataset.examples):
        if dataset._event_timestamp(ex.candidate_event) == 5:
            index = i
            break

    assert index is not None

    out = dataset[index]

    # Candidate timestamp 5 has history items [1, 2, 3, 4].
    # max_seq_len=3 keeps the most recent history items [2, 3, 4].
    assert torch.equal(out["item_ids"], torch.tensor([2, 3, 4]))
    assert torch.equal(out["attention_mask"], torch.tensor([1, 1, 1]))


def test_candidate_item_id_is_current_event_item() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 7, "click", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(n=10),
        max_seq_len=4,
        min_history_len=1,
    )

    out = dataset[0]

    assert out["candidate_item_id"].item() == 7


def test_missing_candidate_item_raises_during_dataset_construction() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 999, "click", 2),
    ]

    with pytest.raises(ValueError, match="Candidate item"):
        RichBehaviorSequenceDataset(
            interactions=interactions,
            items_by_id=make_items_by_id(),
            max_seq_len=4,
            min_history_len=1,
        )


def test_missing_history_item_raises_during_getitem() -> None:
    interactions = [
        make_event(1, 999, "impression", 1),
        make_event(1, 2, "click", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    with pytest.raises(KeyError, match="missing from items_by_id"):
        _ = dataset[0]


def test_unknown_candidate_action_raises_during_getitem() -> None:
    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, "weird_action", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    with pytest.raises(KeyError, match="Unknown action"):
        _ = dataset[0]


def test_unknown_history_action_raises_during_getitem() -> None:
    interactions = [
        make_event(1, 1, "weird_action", 1),
        make_event(1, 2, "click", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=make_items_by_id(),
        max_seq_len=4,
        min_history_len=1,
    )

    with pytest.raises(KeyError, match="Unknown action"):
        _ = dataset[0]


def test_invalid_item_metadata_raises_during_getitem() -> None:
    items_by_id = make_items_by_id()
    items_by_id[1] = make_item(
        item_id=1,
        category_id=0,
        brand_id=1,
        price_bucket_id=1,
    )

    interactions = [
        make_event(1, 1, "impression", 1),
        make_event(1, 2, "click", 2),
    ]

    dataset = RichBehaviorSequenceDataset(
        interactions=interactions,
        items_by_id=items_by_id,
        max_seq_len=4,
        min_history_len=1,
    )

    with pytest.raises(ValueError, match="category_id|non-positive"):
        _ = dataset[0]


def test_equal_timestamps_are_rejected_as_ambiguous_ordering() -> None:
    interactions = [
        make_event(1, 1, "impression", 10),
        make_event(1, 2, "click", 10),
    ]

    with pytest.raises(ValueError, match="Leakage"):
        RichBehaviorSequenceDataset(
            interactions=interactions,
            items_by_id=make_items_by_id(),
            max_seq_len=4,
            min_history_len=1,
        )