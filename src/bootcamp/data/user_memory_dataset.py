"""User-memory dataset utilities for Day 14.

Day 14 idea:
- recent history = current / short-term intent
- memory history = older durable preference
- candidate event = target item/action to score

Critical invariant:
For a candidate event at index i / timestamp t:
    recent history uses only events before i
    memory history uses only events before i
    candidate event is never included in either input
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from collections import defaultdict

import torch
from torch.utils.data import Dataset

from bootcamp.data.synthetic_ecommerce import EcommerceData, Interaction


PAD_ID = 0


@dataclass(frozen=True)
class RecentMemorySplit:
    """Past events split into recent-history and older-memory portions.

    Attributes:
        recent_events: Last `recent_window` events before the candidate.
        memory_events: Older events before the recent window.
        candidate_event: The event being scored/predicted.
    """

    recent_events: list[Interaction]
    memory_events: list[Interaction]
    candidate_event: Interaction


@dataclass(frozen=True)
class UserMemoryExample:
    """One fixed-size model example for memory-augmented ranking.

    recent_* fields are fixed-length recent-history sequences.
    memory_* fields are fixed-length memory-source sequences for now.

    Later, memory_events can be compressed into learned memory slots.
    """

    recent_item_ids: torch.Tensor
    recent_action_ids: torch.Tensor
    recent_category_ids: torch.Tensor
    recent_brand_ids: torch.Tensor
    recent_price_ids: torch.Tensor
    recent_mask: torch.Tensor

    memory_item_ids: torch.Tensor
    memory_action_ids: torch.Tensor
    memory_category_ids: torch.Tensor
    memory_brand_ids: torch.Tensor
    memory_price_ids: torch.Tensor
    memory_mask: torch.Tensor

    candidate_item_id: torch.Tensor
    candidate_category_id: torch.Tensor
    candidate_brand_id: torch.Tensor
    candidate_price_id: torch.Tensor
    label: torch.Tensor


def select_recent_and_memory_events(
    user_events: Sequence[Interaction],
    candidate_index: int,
    recent_window: int,
    memory_window: int | None = None,
) -> RecentMemorySplit:
    """Split a user's timeline into recent history, memory history, and candidate.

    Args:
        user_events: Time-ordered events for one user.
        candidate_index: Index of the candidate event inside `user_events`.
        recent_window: Number of immediately previous events used as recent history.
        memory_window: Optional cap on older events used as memory. If None, use all older
            events before the recent window.

    Returns:
        RecentMemorySplit.

    Example:
        user_events timestamps: [0, 1, 2, 3, 4, 5]
        candidate_index = 5
        recent_window = 2

        past_events = [0, 1, 2, 3, 4]
        recent_events = [3, 4]
        memory_events = [0, 1, 2]
        candidate_event = 5
    """
    if recent_window <= 0:
        raise ValueError("recent_window must be positive")

    if memory_window is not None and memory_window <= 0:
        raise ValueError("memory_window must be positive when provided")

    if candidate_index <= 0:
        raise ValueError("candidate_index must be > 0 so there is past history")

    if candidate_index >= len(user_events):
        raise ValueError(
            f"candidate_index out of range: {candidate_index} for {len(user_events)} events"
        )

    candidate_event = user_events[candidate_index]
    past_events = user_events[:candidate_index]
    recent_events = past_events[-recent_window:]
    memory_events = past_events[:-len(recent_events)]
    if memory_window is not None:
        memory_events = memory_events[-memory_window:]
    candidate_ts = candidate_event.timestamp
    for event in recent_events:
        if event.timestamp >= candidate_ts:
            raise ValueError(f"Recent event timestamp {event.timestamp} is not strictly before candidate {candidate_ts}")
            
    for event in memory_events:
        if event.timestamp >= candidate_ts:
            raise ValueError(f"Memory event timestamp {event.timestamp} is not strictly before candidate {candidate_ts}")

    return RecentMemorySplit(
        candidate_event=candidate_event,
        recent_events=recent_events,
        memory_events=memory_events,
    )


def left_pad_int_sequence(
    values: Sequence[int],
    max_len: int,
    pad_id: int = PAD_ID,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad a sequence of integer IDs to fixed length.

    Args:
        values: Raw integer IDs.
        max_len: Desired fixed length.
        pad_id: Padding value.

    Returns:
        padded_values: LongTensor of shape (max_len,)
        mask: BoolTensor of shape (max_len,), True for real tokens.
    """
    if max_len <= 0:
        raise ValueError("max_len must be positive")

    truncated = list(values)[-max_len:]
    num_real = len(truncated)
    num_pad = max_len - num_real

    padded_values = [pad_id] * num_pad + truncated
    mask = [False] * num_pad + [True] * num_real

    return (
        torch.tensor(padded_values, dtype=torch.long),
        torch.tensor(mask, dtype=torch.bool),
    )


def action_to_id(action: str) -> int:
    """Map synthetic action string to a stable positive ID.

    PAD remains 0.
    """
    mapping = {
        "impression": 1,
        "click": 2,
        "add_to_cart": 3,
        "purchase": 4,
    }

    if action not in mapping:
        raise ValueError(f"unknown action: {action}")

    return mapping[action]


def label_from_action(action: str) -> int:
    """Binary label for ranking.

    Positive actions are click/cart/purchase.
    Impression-only is negative.
    """
    if action == "impression":
        return 0
    if action in {"click", "add_to_cart", "purchase"}:
        return 1

    raise ValueError(f"unknown action: {action}")


class UserMemorySequenceDataset(Dataset[UserMemoryExample]):
    """Dataset for memory-augmented candidate scoring.

    Each example contains:
    - recent history before candidate
    - older memory source before recent history
    - candidate item metadata
    - binary label from candidate action

    This is deliberately example-level memory construction for learning.
    Later serving-style memory can be cached by user_id.
    """

    def __init__(
        self,
        data: EcommerceData,
        recent_window: int,
        memory_window: int,
        min_candidate_index: int | None = None,
    ) -> None:
        if recent_window <= 0:
            raise ValueError("recent_window must be positive")
        if memory_window <= 0:
            raise ValueError("memory_window must be positive")
        if min_candidate_index is not None and min_candidate_index <= 0:
            raise ValueError("min_candidate_index must be positive when provided")

        self.data = data
        self.recent_window = recent_window
        self.memory_window = memory_window

        self.item_by_id = {
            self._raw_item_id(item): item
            for item in data.items
        }

        events_by_user: dict[int, list[Interaction]] = defaultdict(list)
        for event in data.interactions:
            events_by_user[self._event_user_id(event)].append(event)

        self.events_by_user = {}
        for user_id, events in events_by_user.items():
            self.events_by_user[user_id] = sorted(events, key=self._event_timestamp)

        self.examples: list[tuple[int, int]] = []
        for user_id, user_events in self.events_by_user.items():
            for candidate_index in range(1, len(user_events)):
                if min_candidate_index is not None and candidate_index < min_candidate_index:
                    continue

                candidate_item_id = self._event_item_id(user_events[candidate_index])
                if candidate_item_id not in self.item_by_id:
                    raise ValueError(f"candidate item_id not found: {candidate_item_id}")

                self.examples.append((user_id, candidate_index))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> UserMemoryExample:
        user_id, candidate_index = self.examples[idx]
        user_events = self.events_by_user[user_id]

        split = select_recent_and_memory_events(
            user_events=user_events,
            candidate_index=candidate_index,
            recent_window=self.recent_window,
            memory_window=self.memory_window,
        )

        recent_item_ids = [self._event_item_id(event) for event in split.recent_events]
        recent_action_ids = [action_to_id(self._event_action(event)) for event in split.recent_events]
        recent_category_ids = [
            self._item_category_id(self._event_item_id(event))
            for event in split.recent_events
        ]
        recent_brand_ids = [
            self._item_brand_id(self._event_item_id(event))
            for event in split.recent_events
        ]
        recent_price_ids = [
            self._item_price_id(self._event_item_id(event))
            for event in split.recent_events
        ]

        recent_item_ids_tensor, recent_mask = left_pad_int_sequence(
            recent_item_ids,
            max_len=self.recent_window,
            pad_id=PAD_ID,
        )
        recent_action_ids_tensor, _ = left_pad_int_sequence(
            recent_action_ids,
            max_len=self.recent_window,
            pad_id=PAD_ID,
        )
        recent_category_ids_tensor, _ = left_pad_int_sequence(
            recent_category_ids,
            max_len=self.recent_window,
            pad_id=PAD_ID,
        )
        recent_brand_ids_tensor, _ = left_pad_int_sequence(
            recent_brand_ids,
            max_len=self.recent_window,
            pad_id=PAD_ID,
        )
        recent_price_ids_tensor, _ = left_pad_int_sequence(
            recent_price_ids,
            max_len=self.recent_window,
            pad_id=PAD_ID,
        )

        memory_item_ids = [self._event_item_id(event) for event in split.memory_events]
        memory_action_ids = [action_to_id(self._event_action(event)) for event in split.memory_events]
        memory_category_ids = [
            self._item_category_id(self._event_item_id(event))
            for event in split.memory_events
        ]
        memory_brand_ids = [
            self._item_brand_id(self._event_item_id(event))
            for event in split.memory_events
        ]
        memory_price_ids = [
            self._item_price_id(self._event_item_id(event))
            for event in split.memory_events
        ]

        memory_item_ids_tensor, memory_mask = left_pad_int_sequence(
            memory_item_ids,
            max_len=self.memory_window,
            pad_id=PAD_ID,
        )
        memory_action_ids_tensor, _ = left_pad_int_sequence(
            memory_action_ids,
            max_len=self.memory_window,
            pad_id=PAD_ID,
        )
        memory_category_ids_tensor, _ = left_pad_int_sequence(
            memory_category_ids,
            max_len=self.memory_window,
            pad_id=PAD_ID,
        )
        memory_brand_ids_tensor, _ = left_pad_int_sequence(
            memory_brand_ids,
            max_len=self.memory_window,
            pad_id=PAD_ID,
        )
        memory_price_ids_tensor, _ = left_pad_int_sequence(
            memory_price_ids,
            max_len=self.memory_window,
            pad_id=PAD_ID,
        )

        candidate_event = split.candidate_event
        candidate_item_id = self._event_item_id(candidate_event)

        return UserMemoryExample(
            recent_item_ids=recent_item_ids_tensor,
            recent_action_ids=recent_action_ids_tensor,
            recent_category_ids=recent_category_ids_tensor,
            recent_brand_ids=recent_brand_ids_tensor,
            recent_price_ids=recent_price_ids_tensor,
            recent_mask=recent_mask,

            memory_item_ids=memory_item_ids_tensor,
            memory_action_ids=memory_action_ids_tensor,
            memory_category_ids=memory_category_ids_tensor,
            memory_brand_ids=memory_brand_ids_tensor,
            memory_price_ids=memory_price_ids_tensor,
            memory_mask=memory_mask,

            candidate_item_id=torch.tensor(candidate_item_id, dtype=torch.long),
            candidate_category_id=torch.tensor(
                self._item_category_id(candidate_item_id),
                dtype=torch.long,
            ),
            candidate_brand_id=torch.tensor(
                self._item_brand_id(candidate_item_id),
                dtype=torch.long,
            ),
            candidate_price_id=torch.tensor(
                self._item_price_id(candidate_item_id),
                dtype=torch.long,
            ),
            label=torch.tensor(
                label_from_action(self._event_action(candidate_event)),
                dtype=torch.float32,
            ),
        )
    def _raw_item_id(self, item: object) -> int:
        return int(getattr(item, "item_id"))

    def _event_item_id(self, event: Interaction) -> int:
        return int(getattr(event, "item_id"))

    def _event_user_id(self, event: Interaction) -> int:
        return int(getattr(event, "user_id"))

    def _event_timestamp(self, event: Interaction) -> int | float:
        return getattr(event, "timestamp")

    def _event_action(self, event: Interaction) -> str:
        return str(getattr(event, "action"))

    def _item_category_id(self, item_id: int) -> int:
        item = self.item_by_id[item_id]

        if hasattr(item, "category_id"):
            raw_category_id = int(getattr(item, "category_id"))
        else:
            raw_category_id = int(getattr(item, "category"))

        # synthetic_ecommerce categories are 0-based; model reserves 0 for PAD.
        return raw_category_id + 1


    def _item_brand_id(self, item_id: int) -> int:
        item = self.item_by_id[item_id]

        if hasattr(item, "brand_id"):
            raw_brand_id = int(getattr(item, "brand_id"))
        else:
            raw_brand_id = int(getattr(item, "brand"))

        # synthetic_ecommerce brands are likely 0-based; model reserves 0 for PAD.
        return raw_brand_id + 1


    def _item_price_id(self, item_id: int) -> int:
        item = self.item_by_id[item_id]

        if hasattr(item, "price_bucket"):
            raw_price_bucket = int(getattr(item, "price_bucket"))
        elif hasattr(item, "price_bucket_id"):
            raw_price_bucket = int(getattr(item, "price_bucket_id"))
        else:
            raw_price_bucket = int(getattr(item, "price"))

        # synthetic_ecommerce price buckets are 0-based; model reserves 0 for PAD.
        return raw_price_bucket + 1