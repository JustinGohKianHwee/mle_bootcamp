from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from torch.utils.data import DataLoader

from bootcamp.data.long_history_dataset import (
    DEFAULT_SUMMARY_ACTION_ID,
    CompressedLongHistorySequenceDataset,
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
    action: str,
    timestamp: int,
    user_id: int = 1,
) -> DummyInteraction:
    return DummyInteraction(
        user_id=user_id,
        item_id=item_id,
        action=action,
        timestamp=timestamp,
    )


def make_items_by_id() -> dict[int, DummyItem]:
    return {
        1: make_item(1, category_id=1, brand_id=1, price_bucket_id=1),
        2: make_item(2, category_id=1, brand_id=2, price_bucket_id=2),
        3: make_item(3, category_id=2, brand_id=2, price_bucket_id=1),
        4: make_item(4, category_id=2, brand_id=3, price_bucket_id=2),
        5: make_item(5, category_id=3, brand_id=3, price_bucket_id=1),
    }


def make_interactions() -> list[DummyInteraction]:
    return [
        make_event(1, "impression", timestamp=1),
        make_event(2, "click", timestamp=2),
        make_event(3, "impression", timestamp=3),
        make_event(4, "purchase", timestamp=4),
        make_event(5, "impression", timestamp=5),
    ]


def make_dataset(recent_len: int = 2) -> CompressedLongHistorySequenceDataset:
    return CompressedLongHistorySequenceDataset(
        interactions=make_interactions(),
        items_by_id=make_items_by_id(),
        recent_len=recent_len,
        min_history_len=1,
    )


def nonpad_values(example: dict[str, torch.Tensor], key: str) -> list[int]:
    mask = example["attention_mask"].bool()
    return example[key][mask].tolist()


def test_compressed_dataset_returns_same_keys_as_rich_dataset() -> None:
    dataset = make_dataset(recent_len=2)
    example = dataset[0]

    assert set(example) == {
        "item_ids",
        "action_ids",
        "category_ids",
        "brand_ids",
        "price_bucket_ids",
        "attention_mask",
        "candidate_item_id",
        "label",
    }


def test_summary_token_is_inserted_when_older_history_exists() -> None:
    dataset = make_dataset(recent_len=2)

    # Example index 2:
    # candidate timestamp 4
    # history = [item1, item2, item3]
    # recent_len=2 -> older=[item1], recent=[item2,item3]
    example = dataset[2]

    assert nonpad_values(example, "item_ids") == [
        dataset.summary_item_id,
        2,
        3,
    ]


def test_no_summary_token_when_no_older_history_exists() -> None:
    dataset = make_dataset(recent_len=2)

    # Example index 0:
    # candidate timestamp 2
    # history = [item1]
    # no older history because history length <= recent_len
    example = dataset[0]

    assert dataset.summary_item_id not in nonpad_values(example, "item_ids")
    assert nonpad_values(example, "item_ids") == [1]


def test_summary_token_uses_special_item_and_action_ids() -> None:
    dataset = make_dataset(recent_len=2)
    example = dataset[2]

    assert nonpad_values(example, "item_ids")[0] == dataset.summary_item_id
    assert nonpad_values(example, "action_ids")[0] == DEFAULT_SUMMARY_ACTION_ID


def test_summary_token_uses_dominant_category_brand_price() -> None:
    dataset = make_dataset(recent_len=2)

    # Example index 3:
    # candidate timestamp 5
    # history = [item1, item2, item3, item4]
    # recent_len=2 -> older=[item1,item2], recent=[item3,item4]
    #
    # item1: category=1, brand=1, price=1
    # item2: category=1, brand=2, price=2
    #
    # dominant category = 1
    # brand tie 1 vs 2 -> lower wins = 1
    # price tie 1 vs 2 -> lower wins = 1
    example = dataset[3]

    assert nonpad_values(example, "category_ids")[0] == 1
    assert nonpad_values(example, "brand_ids")[0] == 1
    assert nonpad_values(example, "price_bucket_ids")[0] == 1


def test_recent_events_are_kept_raw_and_in_order() -> None:
    dataset = make_dataset(recent_len=2)

    # Example index 3:
    # older summary + recent item3, item4
    example = dataset[3]

    assert nonpad_values(example, "item_ids") == [
        dataset.summary_item_id,
        3,
        4,
    ]


def test_padding_aligns_across_all_feature_fields() -> None:
    dataset = make_dataset(recent_len=2)
    example = dataset[0]

    # max_seq_len = recent_len + 1 = 3
    # one real event => two PADs then one real token
    assert example["attention_mask"].tolist() == [0, 0, 1]

    for key in [
        "item_ids",
        "action_ids",
        "category_ids",
        "brand_ids",
        "price_bucket_ids",
    ]:
        assert example[key][:2].tolist() == [0, 0]
        assert example[key][2].item() > 0


def test_candidate_item_remains_real_item_not_summary_item() -> None:
    dataset = make_dataset(recent_len=2)
    example = dataset[2]

    assert example["candidate_item_id"].item() == 4
    assert example["candidate_item_id"].item() != dataset.summary_item_id


def test_label_matches_candidate_action() -> None:
    dataset = make_dataset(recent_len=2)

    positive_example = dataset[2]  # candidate item4 purchase
    negative_example = dataset[3]  # candidate item5 impression

    assert positive_example["label"].item() == pytest.approx(1.0)
    assert negative_example["label"].item() == pytest.approx(0.0)


def test_dataloader_batches_have_expected_shapes() -> None:
    dataset = make_dataset(recent_len=2)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    batch = next(iter(loader))

    assert batch["item_ids"].shape == (2, 3)
    assert batch["action_ids"].shape == (2, 3)
    assert batch["category_ids"].shape == (2, 3)
    assert batch["brand_ids"].shape == (2, 3)
    assert batch["price_bucket_ids"].shape == (2, 3)
    assert batch["attention_mask"].shape == (2, 3)
    assert batch["candidate_item_id"].shape == (2,)
    assert batch["label"].shape == (2,)


def test_summary_item_id_does_not_collide_with_real_item() -> None:
    with pytest.raises(ValueError, match="summary_item_id"):
        CompressedLongHistorySequenceDataset(
            interactions=make_interactions(),
            items_by_id=make_items_by_id(),
            recent_len=2,
            summary_item_id=1,
        )


def test_summary_action_id_does_not_collide_with_real_action() -> None:
    with pytest.raises(ValueError, match="summary_action_id"):
        CompressedLongHistorySequenceDataset(
            interactions=make_interactions(),
            items_by_id=make_items_by_id(),
            recent_len=2,
            summary_action_id=1,
        )


def test_num_items_and_actions_for_model_include_summary_ids() -> None:
    dataset = make_dataset(recent_len=2)

    assert dataset.num_items_for_model == dataset.summary_item_id
    assert dataset.num_actions_for_model == dataset.summary_action_id