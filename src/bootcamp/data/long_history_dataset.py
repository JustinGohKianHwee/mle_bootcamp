"""Compressed long-history dataset for Day 13.

Represents older history as one summary token plus recent raw events.

Output schema matches RichBehaviorSequenceDataset:
    item_ids
    action_ids
    category_ids
    brand_ids
    price_bucket_ids
    attention_mask
    candidate_item_id
    label
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from bootcamp.data.long_history import build_long_history_view
from bootcamp.data.rich_sequence_dataset import (
    ACTION_TO_ID,
    DEFAULT_PAD_ID,
    DEFAULT_POSITIVE_ACTIONS,
)


DEFAULT_SUMMARY_ACTION_ID = max(ACTION_TO_ID.values()) + 1


@dataclass(frozen=True)
class CompressedLongHistoryExample:
    history_events: tuple[object, ...]
    candidate_event: object


class CompressedLongHistorySequenceDataset(Dataset):
    """Dataset that compresses older history into one summary token.

    Sequence construction:

        full history before candidate
            -> older events + recent raw events

        model sequence
            -> [SUMMARY_TOKEN if older exists] + recent raw events

    The summary token is a real token:
        attention_mask = 1

    It is not PAD and not a candidate item.
    """

    def __init__(
        self,
        *,
        interactions: Sequence[object],
        items_by_id: Mapping[int, object],
        recent_len: int,
        min_history_len: int = 1,
        older_max_events: int | None = None,
        pad_id: int = DEFAULT_PAD_ID,
        summary_item_id: int | None = None,
        summary_action_id: int = DEFAULT_SUMMARY_ACTION_ID,
        positive_actions: frozenset[str] = DEFAULT_POSITIVE_ACTIONS,
    ) -> None:
        self.interactions = tuple(interactions)
        self.items_by_id = dict(items_by_id)
        self.recent_len = recent_len
        self.min_history_len = min_history_len
        self.older_max_events = older_max_events
        self.pad_id = pad_id
        self.summary_item_id = (
            summary_item_id
            if summary_item_id is not None
            else max(self.items_by_id.keys(), default=0) + 1
        )
        self.summary_action_id = summary_action_id
        self.positive_actions = frozenset(positive_actions)

        # One possible summary token + recent raw events.
        self.max_seq_len = recent_len + 1

        self._validate_init_args()
        self.examples = self._build_examples()
        self._validate_examples()

    @property
    def num_items_for_model(self) -> int:
        return max(max(self.items_by_id), self.summary_item_id)

    @property
    def num_actions_for_model(self) -> int:
        return max(max(ACTION_TO_ID.values()), self.summary_action_id)

    def _validate_init_args(self) -> None:
        if self.recent_len < 0:
            raise ValueError("recent_len must be >= 0.")
        if self.min_history_len < 0:
            raise ValueError("min_history_len must be >= 0.")
        if self.older_max_events is not None and self.older_max_events <= 0:
            raise ValueError("older_max_events must be positive when provided.")
        if not self.items_by_id:
            raise ValueError("items_by_id must be non-empty.")
        if self.pad_id != 0:
            raise ValueError("Only pad_id=0 is currently supported.")
        if self.pad_id in self.items_by_id:
            raise ValueError(f"items_by_id must not contain PAD item id {self.pad_id}.")
        if self.summary_item_id <= 0:
            raise ValueError("summary_item_id must be positive.")
        if self.summary_item_id == self.pad_id:
            raise ValueError("summary_item_id must not equal pad_id.")
        if self.summary_item_id in self.items_by_id:
            raise ValueError("summary_item_id must not collide with a real item id.")
        if self.summary_action_id <= 0:
            raise ValueError("summary_action_id must be positive.")
        if self.summary_action_id in ACTION_TO_ID.values():
            raise ValueError("summary_action_id must not collide with real action ids.")

        known_actions = set(ACTION_TO_ID)
        unknown_positive = self.positive_actions - known_actions
        if unknown_positive:
            raise ValueError(f"Unknown positive actions: {sorted(unknown_positive)}")

    def _build_examples(self) -> list[CompressedLongHistoryExample]:
        user_to_events: dict[int, list[object]] = defaultdict(list)

        for event in self.interactions:
            user_to_events[self._event_user_id(event)].append(event)

        examples: list[CompressedLongHistoryExample] = []

        for user_id in sorted(user_to_events):
            events = sorted(
                user_to_events[user_id],
                key=lambda event: self._event_timestamp(event),
            )

            for idx, candidate_event in enumerate(events):
                history_events = tuple(events[:idx])
                if len(history_events) < self.min_history_len:
                    continue

                examples.append(
                    CompressedLongHistoryExample(
                        history_events=history_events,
                        candidate_event=candidate_event,
                    )
                )

        return examples

    def _validate_examples(self) -> None:
        for ex in self.examples:
            candidate_ts = self._event_timestamp(ex.candidate_event)

            if len(ex.history_events) < self.min_history_len:
                raise ValueError("Example has shorter history than min_history_len.")

            for hist_event in ex.history_events:
                hist_ts = self._event_timestamp(hist_event)
                if hist_ts >= candidate_ts:
                    raise ValueError(
                        "History event timestamp must be strictly before candidate timestamp."
                    )

            candidate_item_id = self._event_item_id(ex.candidate_event)
            if candidate_item_id not in self.items_by_id:
                raise ValueError(f"Unknown candidate item_id: {candidate_item_id}")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ex = self.examples[idx]

        view = build_long_history_view(
            ex.history_events,
            items_by_id=self.items_by_id,
            recent_len=self.recent_len,
            older_max_events=self.older_max_events,
            positive_actions=self.positive_actions,
        )

        item_ids: list[int] = []
        action_ids: list[int] = []
        category_ids: list[int] = []
        brand_ids: list[int] = []
        price_bucket_ids: list[int] = []

        if view.older_summary is not None:
            item_ids.append(self.summary_item_id)
            action_ids.append(self.summary_action_id)
            category_ids.append(view.older_summary.dominant_category_id)
            brand_ids.append(view.older_summary.dominant_brand_id)
            price_bucket_ids.append(view.older_summary.dominant_price_bucket_id)

        for event in view.recent_events:
            (
                item_id,
                action_id,
                category_id,
                brand_id,
                price_bucket_id,
            ) = self._event_to_feature_ids(event)

            item_ids.append(item_id)
            action_ids.append(action_id)
            category_ids.append(category_id)
            brand_ids.append(brand_id)
            price_bucket_ids.append(price_bucket_id)

        if len(item_ids) > self.max_seq_len:
            raise RuntimeError(
                f"Compressed sequence length {len(item_ids)} exceeds max_seq_len "
                f"{self.max_seq_len}."
            )

        pad_len = self.max_seq_len - len(item_ids)

        out = {
            "item_ids": self._make_sequence_tensor(item_ids, pad_len),
            "action_ids": self._make_sequence_tensor(action_ids, pad_len),
            "category_ids": self._make_sequence_tensor(category_ids, pad_len),
            "brand_ids": self._make_sequence_tensor(brand_ids, pad_len),
            "price_bucket_ids": self._make_sequence_tensor(price_bucket_ids, pad_len),
            "attention_mask": torch.tensor(
                [0] * pad_len + [1] * len(item_ids),
                dtype=torch.long,
            ),
            "candidate_item_id": torch.tensor(
                self._event_item_id(ex.candidate_event),
                dtype=torch.long,
            ),
            "label": torch.tensor(
                self._label_from_event(ex.candidate_event),
                dtype=torch.float32,
            ),
        }

        self._validate_tensor_example(out)
        return out

    def _make_sequence_tensor(self, values: list[int], pad_len: int) -> torch.Tensor:
        return torch.tensor(
            [self.pad_id] * pad_len + values,
            dtype=torch.long,
        )

    def _event_to_feature_ids(
        self,
        event: object,
    ) -> tuple[int, int, int, int, int]:
        item_id = self._event_item_id(event)
        action = self._event_action(event)

        if item_id not in self.items_by_id:
            raise ValueError(f"Unknown item_id in history: {item_id}")
        if action not in ACTION_TO_ID:
            raise ValueError(f"Unknown action: {action}")

        item = self.items_by_id[item_id]

        action_id = ACTION_TO_ID[action]
        category_id = self._item_category_id(item)
        brand_id = self._item_brand_id(item)
        price_bucket_id = self._item_price_bucket_id(item)

        for name, value in {
            "item_id": item_id,
            "action_id": action_id,
            "category_id": category_id,
            "brand_id": brand_id,
            "price_bucket_id": price_bucket_id,
        }.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive for real tokens, got {value}.")
            if value == self.pad_id:
                raise ValueError(f"{name} must not equal pad_id.")

        return item_id, action_id, category_id, brand_id, price_bucket_id

    def _label_from_event(self, event: object) -> float:
        return 1.0 if self._event_action(event) in self.positive_actions else 0.0

    def _validate_tensor_example(self, out: dict[str, torch.Tensor]) -> None:
        required = {
            "item_ids",
            "action_ids",
            "category_ids",
            "brand_ids",
            "price_bucket_ids",
            "attention_mask",
            "candidate_item_id",
            "label",
        }
        if set(out) != required:
            raise ValueError(f"Unexpected output keys: {sorted(out)}")

        sequence_keys = [
            "item_ids",
            "action_ids",
            "category_ids",
            "brand_ids",
            "price_bucket_ids",
            "attention_mask",
        ]

        for key in sequence_keys:
            if out[key].shape != (self.max_seq_len,):
                raise ValueError(
                    f"{key} must have shape ({self.max_seq_len},), got {out[key].shape}"
                )

        if out["candidate_item_id"].ndim != 0:
            raise ValueError("candidate_item_id must be scalar.")
        if out["label"].ndim != 0:
            raise ValueError("label must be scalar.")

        attention_mask = out["attention_mask"]
        if not torch.all((attention_mask == 0) | (attention_mask == 1)):
            raise ValueError("attention_mask must be binary.")

        pad_positions = attention_mask == 0
        real_positions = attention_mask == 1

        for key in [
            "item_ids",
            "action_ids",
            "category_ids",
            "brand_ids",
            "price_bucket_ids",
        ]:
            if torch.any(out[key][pad_positions] != self.pad_id):
                raise ValueError(f"{key} has non-pad values at PAD positions.")
            if torch.any(out[key][real_positions] == self.pad_id):
                raise ValueError(f"{key} has pad_id at real positions.")

        if int(out["candidate_item_id"].item()) == self.summary_item_id:
            raise ValueError("candidate_item_id must not be the summary item id.")

    def _get_field(self, obj: object, name: str) -> object:
        if isinstance(obj, Mapping):
            if name not in obj:
                raise AttributeError(f"Mapping object is missing key {name!r}.")
            return obj[name]

        if not hasattr(obj, name):
            raise AttributeError(f"Object {obj!r} is missing attribute {name!r}.")

        return getattr(obj, name)

    def _event_user_id(self, event: object) -> int:
        return int(self._get_field(event, "user_id"))

    def _event_item_id(self, event: object) -> int:
        return int(self._get_field(event, "item_id"))

    def _event_action(self, event: object) -> str:
        return str(self._get_field(event, "action"))

    def _event_timestamp(self, event: object) -> int:
        return int(self._get_field(event, "timestamp"))

    def _item_category_id(self, item: object) -> int:
        return int(self._get_field(item, "category_id"))

    def _item_brand_id(self, item: object) -> int:
        return int(self._get_field(item, "brand_id"))

    def _item_price_bucket_id(self, item: object) -> int:
        return int(self._get_field(item, "price_bucket_id"))