"""Rich behavior-sequence dataset for BST/LONGER-style ranking.

Day 13 skeleton.

Goal:
    Build fixed-past-history ranking examples:

        past rich behavior sequence + candidate item -> binary label

Each history position has parallel feature IDs:

    item_ids[t]
    action_ids[t]
    category_ids[t]
    brand_ids[t]
    price_bucket_ids[t]

All sequence fields must have shape (T,). In a batch, they become (B, T).

Important:
    This is NOT next-item causal training.
    This is fixed-past-history candidate scoring.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


DEFAULT_PAD_ID = 0

# Adjust names to match your synthetic_ecommerce.py actions.
ACTION_TO_ID: dict[str, int] = {
    "impression": 1,
    "click": 2,
    "add_to_cart": 3,
    "purchase": 4,
}

DEFAULT_POSITIVE_ACTIONS = frozenset({"click", "add_to_cart", "purchase"})


@dataclass(frozen=True)
class RichBehaviorExample:
    """One fixed-history ranking example before tensorization.

    history_events:
        Events strictly before candidate_event.
    candidate_event:
        The event whose item becomes the candidate and whose action becomes the label.
    """

    history_events: Sequence[object]
    candidate_event: object


class RichBehaviorSequenceDataset(Dataset):
    """Dataset returning rich fixed-history ranking examples.

    Returned example keys:
        item_ids:         (T,)
        action_ids:       (T,)
        category_ids:     (T,)
        brand_ids:        (T,)
        price_bucket_ids: (T,)
        attention_mask:   (T,)
        candidate_item_id: scalar long
        label:            scalar float
    """

    def __init__(
        self,
        interactions: Sequence[object],
        items_by_id: Mapping[int, object],
        max_seq_len: int,
        positive_actions: set[str] | frozenset[str] = DEFAULT_POSITIVE_ACTIONS,
        min_history_len: int = 1,
        pad_id: int = DEFAULT_PAD_ID,
    ) -> None:
        self.interactions = list(interactions)
        self.items_by_id = dict(items_by_id)
        self.max_seq_len = max_seq_len
        self.positive_actions = frozenset(positive_actions)
        self.min_history_len = min_history_len
        self.pad_id = pad_id

        self._validate_init_args()

        self.examples: list[RichBehaviorExample] = self._build_examples()

        self._validate_examples()

    def _validate_init_args(self) -> None:
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")
        if self.min_history_len < 0:
            raise ValueError("min_history_len must be non-negative.")
        if not self.items_by_id:
            raise ValueError("items_by_id must not be empty.")
        if self.pad_id in self.items_by_id:
            raise ValueError(f"items_by_id must not contain PAD item id {self.pad_id}.")
        unknown_positive = self.positive_actions - set(ACTION_TO_ID)
        if unknown_positive:
            raise ValueError(f"Unknown positive actions: {sorted(unknown_positive)}")

    def _build_examples(self) -> list[RichBehaviorExample]:
        user_to_events = defaultdict(list)

        for event in self.interactions:
            user_id = self._event_user_id(event)
            user_to_events[user_id].append(event)

        examples: list[RichBehaviorExample] = []

        for user_id in sorted(user_to_events):
            events = sorted(
                user_to_events[user_id],
                key=lambda e: self._event_timestamp(e),
            )

            for i in range(len(events)):
                history = events[:i]
                if len(history) < self.min_history_len:
                    continue

                candidate_event = events[i]
                examples.append(
                    RichBehaviorExample(
                        history_events=tuple(history),
                        candidate_event=candidate_event,
                    )
                )

        return examples

    def _validate_examples(self) -> None:
        for ex in self.examples:
            if len(ex.history_events) < self.min_history_len:
                raise ValueError("Example has shorter history than min_history_len.")

            candidate_ts = self._event_timestamp(ex.candidate_event)
            for hist_event in ex.history_events:
                if self._event_timestamp(hist_event) >= candidate_ts:
                    raise ValueError(
                        "Leakage: history event timestamp is not before candidate timestamp."
                    )

            candidate_item_id = self._event_item_id(ex.candidate_event)
            if candidate_item_id not in self.items_by_id:
                raise ValueError(f"Candidate item {candidate_item_id} missing from items_by_id.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        ex = self.examples[index]
        hist_events = ex.history_events

        if len(hist_events) > self.max_seq_len:
            hist_events = hist_events[-(self.max_seq_len):]
        pad_len = self.max_seq_len - len(hist_events)

        hist_item_ids = []
        hist_action_ids = []
        hist_cat_ids = []
        hist_brand_ids = []
        hist_price_ids = []

        for event in hist_events:
            i_id, a_id, c_id, b_id, p_id = self._event_to_feature_ids(event)
            hist_item_ids.append(i_id)
            hist_action_ids.append(a_id)
            hist_cat_ids.append(c_id)
            hist_brand_ids.append(b_id)
            hist_price_ids.append(p_id)

        padded_items = [self.pad_id] * pad_len + hist_item_ids
        padded_actions = [self.pad_id] * pad_len + hist_action_ids
        padded_cats = [self.pad_id] * pad_len + hist_cat_ids
        padded_brands = [self.pad_id] * pad_len + hist_brand_ids
        padded_prices = [self.pad_id] * pad_len + hist_price_ids

        attention_mask = [0] * pad_len + [1] * len(hist_events)

        candidate_item_id = self._event_item_id(ex.candidate_event)
        label = self._label_from_event(ex.candidate_event)

        out = {
            "item_ids": torch.tensor(padded_items, dtype=torch.long),
            "action_ids": torch.tensor(padded_actions, dtype=torch.long),
            "category_ids": torch.tensor(padded_cats, dtype=torch.long),
            "brand_ids": torch.tensor(padded_brands, dtype=torch.long),
            "price_bucket_ids": torch.tensor(padded_prices, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "candidate_item_id": torch.tensor(candidate_item_id, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.float32),
        }

        self._validate_tensor_example(out)
        return out
        

    # ---------------------------------------------------------------------
    # Feature extraction helpers.
    # These are intentionally thin wrappers around your synthetic dataclasses.
    # Adjust attribute names only if your repo uses different names.
    # ---------------------------------------------------------------------

    def _event_user_id(self, event: object) -> int:
        return int(getattr(event, "user_id"))

    def _event_item_id(self, event: object) -> int:
        return int(getattr(event, "item_id"))

    def _event_action(self, event: object) -> str:
        return str(getattr(event, "action"))

    def _event_timestamp(self, event: object) -> int:
        return int(getattr(event, "timestamp"))

    def _item_category_id(self, item: object) -> int:
        return int(getattr(item, "category_id", getattr(item, "category", None)))

    def _item_brand_id(self, item: object) -> int:
        return int(getattr(item, "brand_id", getattr(item, "brand", None)))

    def _item_price_bucket_id(self, item: object) -> int:
        return int(getattr(item, "price_bucket_id", getattr(item, "price_bucket", None)))

    def _event_to_feature_ids(self, event: object) -> tuple[int, int, int, int, int]:
        """Return item/action/category/brand/price IDs for one event.

        Returns:
            (item_id, action_id, category_id, brand_id, price_bucket_id)
        """
        item_id = self._event_item_id(event)
        action = self._event_action(event)

        if item_id not in self.items_by_id:
            raise KeyError(f"Item {item_id} missing from items_by_id.")
        if action not in ACTION_TO_ID:
            raise KeyError(f"Unknown action: {action}")

        item = self.items_by_id[item_id]

        action_id = ACTION_TO_ID[action]
            
        category_id = self._item_category_id(item)
        brand_id = self._item_brand_id(item)
        price_bucket_id = self._item_price_bucket_id(item)
        
        for name, value in {
            "category_id": category_id,
            "brand_id": brand_id,
            "price_bucket_id": price_bucket_id,
        }.items():
            if value == self.pad_id:
                raise ValueError(f"{name} must not equal pad_id for real item {item_id}.")
            if self.pad_id == 0 and value <= 0:
                raise ValueError(f"{name} must be positive for real item {item_id}, got {value}.")

        return item_id, action_id, category_id, brand_id, price_bucket_id

    def _label_from_event(self, event: object) -> float:
        action = self._event_action(event)
        if action not in ACTION_TO_ID:
            raise KeyError(f"Unknown action: {action}")
        return 1.0 if action in self.positive_actions else 0.0

    # ---------------------------------------------------------------------
    # Validation helpers for __getitem__ output.
    # Call this before returning the dict.
    # ---------------------------------------------------------------------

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
        missing = required - set(out)
        extra = set(out) - required
        if missing:
            raise ValueError(f"Missing keys: {sorted(missing)}")
        if extra:
            raise ValueError(f"Unexpected keys: {sorted(extra)}")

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
                raise ValueError(f"{key} must have shape ({self.max_seq_len},), got {out[key].shape}")

        if out["candidate_item_id"].ndim != 0:
            raise ValueError("candidate_item_id must be a scalar tensor.")
        if out["label"].ndim != 0:
            raise ValueError("label must be a scalar tensor.")

        mask = out["attention_mask"]
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("attention_mask must be binary 0/1.")

        # PAD alignment:
        # wherever mask == 0, every feature field must be self.pad_id.
        pad_positions = mask == 0
        for key in ["item_ids", "action_ids", "category_ids", "brand_ids", "price_bucket_ids"]:
            if not torch.all(out[key][pad_positions] == self.pad_id):
                raise ValueError(f"{key} has non-PAD values where attention_mask == 0.")

        # Real-token sanity:
        # wherever mask == 1, every feature ID should be > 0.
        real_positions = mask == 1
        for key in ["item_ids", "action_ids", "category_ids", "brand_ids", "price_bucket_ids"]:
            if torch.any(out[key][real_positions] == self.pad_id):
                raise ValueError(f"{key} has PAD values where attention_mask == 1.")

            if self.pad_id == 0 and torch.any(out[key][real_positions] <= 0):
                raise ValueError(f"{key} has non-positive values where attention_mask == 1.")

        label_value = float(out["label"].item())
        if label_value not in (0.0, 1.0):
            raise ValueError(f"label must be 0.0 or 1.0, got {label_value}.")