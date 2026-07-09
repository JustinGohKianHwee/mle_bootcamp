"""Tests for Day 14 user-memory dataset utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from bootcamp.data.user_memory_dataset import (
    RecentMemorySplit,
    left_pad_int_sequence,
    select_recent_and_memory_events,
)
from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate
from bootcamp.data.user_memory_dataset import UserMemorySequenceDataset


@dataclass(frozen=True)
class DummyInteraction:
    user_id: int
    item_id: int
    action: str
    timestamp: int


def make_events(n: int) -> list[DummyInteraction]:
    return [
        DummyInteraction(
            user_id=1,
            item_id=100 + i,
            action="click",
            timestamp=i,
        )
        for i in range(n)
    ]


def test_select_recent_and_memory_events_basic_split() -> None:
    events = make_events(6)

    split = select_recent_and_memory_events(
        user_events=events,  # type: ignore[arg-type]
        candidate_index=5,
        recent_window=2,
        memory_window=None,
    )

    assert isinstance(split, RecentMemorySplit)

    assert [e.timestamp for e in split.recent_events] == [3, 4]
    assert [e.timestamp for e in split.memory_events] == [0, 1, 2]
    assert split.candidate_event.timestamp == 5


def test_candidate_event_not_in_recent_or_memory() -> None:
    events = make_events(6)

    split = select_recent_and_memory_events(
        user_events=events,  # type: ignore[arg-type]
        candidate_index=5,
        recent_window=2,
        memory_window=None,
    )

    candidate_ts = split.candidate_event.timestamp

    assert all(e.timestamp != candidate_ts for e in split.recent_events)
    assert all(e.timestamp != candidate_ts for e in split.memory_events)


def test_recent_and_memory_are_strictly_before_candidate() -> None:
    events = make_events(8)

    split = select_recent_and_memory_events(
        user_events=events,  # type: ignore[arg-type]
        candidate_index=6,
        recent_window=3,
        memory_window=None,
    )

    candidate_ts = split.candidate_event.timestamp

    assert all(e.timestamp < candidate_ts for e in split.recent_events)
    assert all(e.timestamp < candidate_ts for e in split.memory_events)


def test_recent_and_memory_do_not_overlap() -> None:
    events = make_events(10)

    split = select_recent_and_memory_events(
        user_events=events,  # type: ignore[arg-type]
        candidate_index=8,
        recent_window=3,
        memory_window=None,
    )

    recent_timestamps = {e.timestamp for e in split.recent_events}
    memory_timestamps = {e.timestamp for e in split.memory_events}

    assert recent_timestamps.isdisjoint(memory_timestamps)


def test_memory_window_keeps_most_recent_memory_events() -> None:
    events = make_events(10)

    split = select_recent_and_memory_events(
        user_events=events,  # type: ignore[arg-type]
        candidate_index=9,
        recent_window=2,
        memory_window=3,
    )

    # user events = [0,1,2,3,4,5,6,7,8,9]
    # candidate = 9
    # past = [0,1,2,3,4,5,6,7,8]
    # recent = [7,8]
    # older memory before cap = [0,1,2,3,4,5,6]
    # memory_window=3 keeps [4,5,6]
    assert [e.timestamp for e in split.recent_events] == [7, 8]
    assert [e.timestamp for e in split.memory_events] == [4, 5, 6]
    assert split.candidate_event.timestamp == 9


def test_early_candidate_can_have_empty_memory() -> None:
    events = make_events(3)

    split = select_recent_and_memory_events(
        user_events=events,  # type: ignore[arg-type]
        candidate_index=1,
        recent_window=2,
        memory_window=None,
    )

    assert [e.timestamp for e in split.recent_events] == [0]
    assert split.memory_events == []
    assert split.candidate_event.timestamp == 1


def test_select_rejects_non_positive_recent_window() -> None:
    events = make_events(4)

    with pytest.raises(ValueError, match="recent_window must be positive"):
        select_recent_and_memory_events(
            user_events=events,  # type: ignore[arg-type]
            candidate_index=2,
            recent_window=0,
            memory_window=None,
        )


def test_select_rejects_non_positive_memory_window() -> None:
    events = make_events(4)

    with pytest.raises(ValueError, match="memory_window must be positive"):
        select_recent_and_memory_events(
            user_events=events,  # type: ignore[arg-type]
            candidate_index=2,
            recent_window=1,
            memory_window=0,
        )


def test_select_rejects_candidate_index_zero() -> None:
    events = make_events(4)

    with pytest.raises(ValueError, match="candidate_index must be > 0"):
        select_recent_and_memory_events(
            user_events=events,  # type: ignore[arg-type]
            candidate_index=0,
            recent_window=1,
            memory_window=None,
        )


def test_select_rejects_candidate_index_out_of_range() -> None:
    events = make_events(4)

    with pytest.raises(ValueError, match="candidate_index out of range"):
        select_recent_and_memory_events(
            user_events=events,  # type: ignore[arg-type]
            candidate_index=4,
            recent_window=1,
            memory_window=None,
        )


def test_left_pad_int_sequence_left_pads_short_sequence() -> None:
    values, mask = left_pad_int_sequence([7, 8], max_len=5, pad_id=0)

    assert values.dtype == torch.long
    assert mask.dtype == torch.bool

    assert values.tolist() == [0, 0, 0, 7, 8]
    assert mask.tolist() == [False, False, False, True, True]


def test_left_pad_int_sequence_truncates_to_most_recent_values() -> None:
    values, mask = left_pad_int_sequence([1, 2, 3, 4, 5], max_len=3, pad_id=0)

    assert values.tolist() == [3, 4, 5]
    assert mask.tolist() == [True, True, True]


def test_left_pad_int_sequence_handles_empty_sequence() -> None:
    values, mask = left_pad_int_sequence([], max_len=4, pad_id=0)

    assert values.tolist() == [0, 0, 0, 0]
    assert mask.tolist() == [False, False, False, False]


def test_left_pad_int_sequence_rejects_non_positive_max_len() -> None:
    with pytest.raises(ValueError, match="max_len must be positive"):
        left_pad_int_sequence([1, 2], max_len=0, pad_id=0)

from bootcamp.data.synthetic_ecommerce import generate
from bootcamp.data.user_memory_dataset import UserMemorySequenceDataset


def test_user_memory_dataset_builds_examples_from_synthetic_data() -> None:
    data = generate(
        EcommerceConfig(
            n_users=4,
            n_items=20,
            avg_events_per_user=8,
            seed=123,
        )
    )

    dataset = UserMemorySequenceDataset(
        data=data,
        recent_window=3,
        memory_window=4,
    )

    assert len(dataset) > 0


def test_user_memory_dataset_getitem_shapes_and_dtypes() -> None:
    data = generate(
        EcommerceConfig(
            n_users=4,
            n_items=20,
            avg_events_per_user=8,
            seed=123,
        )
    )

    dataset = UserMemorySequenceDataset(
        data=data,
        recent_window=3,
        memory_window=4,
    )

    example = dataset[0]

    assert example.recent_item_ids.shape == (3,)
    assert example.recent_action_ids.shape == (3,)
    assert example.recent_category_ids.shape == (3,)
    assert example.recent_brand_ids.shape == (3,)
    assert example.recent_price_ids.shape == (3,)
    assert example.recent_mask.shape == (3,)

    assert example.memory_item_ids.shape == (4,)
    assert example.memory_action_ids.shape == (4,)
    assert example.memory_category_ids.shape == (4,)
    assert example.memory_brand_ids.shape == (4,)
    assert example.memory_price_ids.shape == (4,)
    assert example.memory_mask.shape == (4,)

    assert example.recent_item_ids.dtype == torch.long
    assert example.recent_action_ids.dtype == torch.long
    assert example.recent_category_ids.dtype == torch.long
    assert example.recent_brand_ids.dtype == torch.long
    assert example.recent_price_ids.dtype == torch.long
    assert example.recent_mask.dtype == torch.bool

    assert example.memory_item_ids.dtype == torch.long
    assert example.memory_action_ids.dtype == torch.long
    assert example.memory_category_ids.dtype == torch.long
    assert example.memory_brand_ids.dtype == torch.long
    assert example.memory_price_ids.dtype == torch.long
    assert example.memory_mask.dtype == torch.bool

    assert example.candidate_item_id.ndim == 0
    assert example.candidate_category_id.ndim == 0
    assert example.candidate_brand_id.ndim == 0
    assert example.candidate_price_id.ndim == 0
    assert example.label.ndim == 0

    assert example.label.dtype == torch.float32
    assert example.label.item() in {0.0, 1.0}


def test_user_memory_dataset_respects_min_candidate_index() -> None:
    data = generate(
        EcommerceConfig(
            n_users=3,
            n_items=20,
            avg_events_per_user=10,
            seed=123,
        )
    )

    dataset = UserMemorySequenceDataset(
        data=data,
        recent_window=3,
        memory_window=4,
        min_candidate_index=5,
    )

    assert len(dataset) > 0

    for _, candidate_index in dataset.examples:
        assert candidate_index >= 5


def test_user_memory_dataset_getitem_has_no_future_leakage() -> None:
    data = generate(
        EcommerceConfig(
            n_users=3,
            n_items=20,
            avg_events_per_user=10,
            seed=123,
        )
    )

    dataset = UserMemorySequenceDataset(
        data=data,
        recent_window=3,
        memory_window=4,
    )

    for idx in range(min(len(dataset), 20)):
        user_id, candidate_index = dataset.examples[idx]
        user_events = dataset.events_by_user[user_id]

        split = select_recent_and_memory_events(
            user_events=user_events,
            candidate_index=candidate_index,
            recent_window=dataset.recent_window,
            memory_window=dataset.memory_window,
        )

        candidate_ts = split.candidate_event.timestamp

        assert all(event.timestamp < candidate_ts for event in split.recent_events)
        assert all(event.timestamp < candidate_ts for event in split.memory_events)

        assert split.candidate_event not in split.recent_events
        assert split.candidate_event not in split.memory_events