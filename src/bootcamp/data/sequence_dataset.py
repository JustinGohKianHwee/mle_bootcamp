"""Behavior-sequence dataset for sequential recommenders (Days 4–6).

Turns per-user time-ordered events into fixed-length training sequences for next-item
(SASRec, causal) and masked-item (BERT4Rec, Cloze) objectives.

Key correctness concerns (let the day's review catch these):
- strict time ordering; no future leakage into the past
- left-padding/truncation to a max sequence length
- correct target construction (shift-by-one for causal; masked positions for Cloze)
"""

from __future__ import annotations
import torch
from torch.utils.data import Dataset

from collections.abc import Sequence
from dataclasses import dataclass
import random


class NextItemDataset(Dataset):
    """Causal next-item dataset (SASRec-style).

    For a sequence [i1, i2, ..., iN], inputs are [i1..i_{N-1}] and targets are
    [i2..iN] (predict the next item at each position).

    Returns left-padded input_ids, shifted target_ids, and attention_mask tensors.
    Padding target positions use pad_id and should be ignored in the loss.
    """

    def __init__(
        self,
        sessions: list[list[int]],
        max_len: int,
        pad_id: int = 0,
    ):
        if max_len <= 0:
            raise ValueError("max_len must be positive")

        if any(len(session) < 2 for session in sessions):
            raise ValueError("Each session must contain at least 2 items for next-item prediction")
        self.sessions = [list(session) for session in sessions]
        self.max_len = max_len
        self.pad_id = pad_id
    
    def __len__(self) -> int:
        return len(self.sessions)
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        session = self.sessions[idx]
        input_seq = session[:-1]
        target_seq = session[1:]
        if len(input_seq) > self.max_len:
            input_seq = input_seq[-self.max_len:]
            target_seq = target_seq[-self.max_len:]
        
        pad_len = self.max_len - len(input_seq)

        padded_input = [self.pad_id] * pad_len + input_seq
        padded_target = [self.pad_id] * pad_len + target_seq

        attention_mask = [0] * pad_len + [1] * len(input_seq)

        return {
            "input_ids": torch.tensor(padded_input, dtype=torch.long),
            "target_ids": torch.tensor(padded_target, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.bool)
        }


@dataclass(frozen=True)
class MaskedItemBatch:
    """
    Optional convenience container for documenting shapes.

    input_ids:      (T,) int64
    labels:         (T,) int64
    attention_mask: (T,) bool or int64, 1 for real token, 0 for PAD
    """
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor


class MaskedItemDataset(Dataset):
    """
    BERT4Rec-style masked item dataset.

    Converts user item sequences into fixed-length masked-item examples.

    Token conventions:
    - 0 = PAD
    - 1..num_items = real item IDs
    - mask_token_id = num_items + 1 by default

    Returns:
        {
            "input_ids":      LongTensor[T],
            "labels":         LongTensor[T],
            "attention_mask": LongTensor[T],
        }

    Core invariant:
    - labels[pos] == original item id only if input_ids[pos] was replaced by MASK
    - labels[pos] == ignore_index everywhere else
    - PAD positions are never masked
    """

    def __init__(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        num_items: int,
        max_seq_len: int,
        mask_prob: float = 0.15,
        mask_token_id: int | None = None,
        pad_token_id: int = 0,
        ignore_index: int = -100,
        seed: int = 0,
    ) -> None:
        if num_items <= 0:
            raise ValueError(f"num_items must be positive, got {num_items}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if not 0.0 < mask_prob <= 1.0:
            raise ValueError(f"mask_prob must be in (0, 1], got {mask_prob}")
        if pad_token_id != 0:
            raise ValueError("This bootcamp repo assumes pad_token_id == 0")
        if ignore_index in range(1, num_items + 1):
            raise ValueError("ignore_index must not collide with real item IDs")

        self.sequences = [list(seq) for seq in sequences]
        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.mask_prob = mask_prob
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id if mask_token_id is not None else num_items + 1
        self.ignore_index = ignore_index
        self.seed = seed

        if self.mask_token_id <= num_items:
            raise ValueError(
                f"mask_token_id must be outside real item range 1..{num_items}, "
                f"got {self.mask_token_id}"
            )
        if self.mask_token_id == self.pad_token_id:
            raise ValueError("mask_token_id must not equal pad_token_id")

        for i, seq in enumerate(self.sequences):
            self._validate_sequence(seq, index=i)

    def _validate_sequence(self, seq: Sequence[int], *, index: int) -> None:
        if len(seq) == 0:
            raise ValueError(f"sequence at index {index} is empty")

        for item_id in seq:
            if not isinstance(item_id, int):
                raise TypeError(
                    f"sequence {index} contains non-int item_id: {item_id!r}"
                )
            if item_id < 1 or item_id > self.num_items:
                raise ValueError(
                    f"sequence {index} contains item_id {item_id}; "
                    f"expected IDs in 1..{self.num_items}. "
                    "Do not include PAD in raw sequences."
                )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < 0 or idx >= len(self.sequences):
            raise IndexError(idx)

        truncated = self.sequences[idx]
        if len(truncated) > self.max_seq_len:
            truncated = truncated[-self.max_seq_len:]
        pad_len = self.max_seq_len - len(truncated)

        padded = [self.pad_token_id] * pad_len + truncated

        if len(padded) != self.max_seq_len:
            raise RuntimeError(
                f"internal error: expected padded length {self.max_seq_len}, "
                f"got {len(padded)}"
            )

        rng = random.Random(self.seed + idx)

        input_ids = list(padded)
        labels = [self.ignore_index] * self.max_seq_len
        candidate_positions = [pos for pos, itemid in enumerate(padded) if itemid != self.pad_token_id]
        if not candidate_positions:
            raise RuntimeError("validated non-empty sequence produced no candidate positions")
        
        masked_positions = [pos for pos in candidate_positions if rng.random() < self.mask_prob]
        if not masked_positions and candidate_positions:
            masked_positions = [rng.choice(candidate_positions)]

        for pos in masked_positions:
            labels[pos] = padded[pos]
            input_ids[pos] = self.mask_token_id

        attention_mask = [
            0 if token == self.pad_token_id else 1
            for token in padded
        ]

        input_tensor = torch.tensor(input_ids, dtype=torch.long)
        label_tensor = torch.tensor(labels, dtype=torch.long)
        attention_tensor = torch.tensor(attention_mask, dtype=torch.long)

        self._validate_example(
            input_ids=input_tensor,
            labels=label_tensor,
            attention_mask=attention_tensor,
        )

        return {
            "input_ids": input_tensor,
            "labels": label_tensor,
            "attention_mask": attention_tensor,
        }

    def _validate_example(
        self,
        *,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> None:
        if input_ids.shape != (self.max_seq_len,):
            raise RuntimeError(f"bad input_ids shape: {tuple(input_ids.shape)}")
        if labels.shape != (self.max_seq_len,):
            raise RuntimeError(f"bad labels shape: {tuple(labels.shape)}")
        if attention_mask.shape != (self.max_seq_len,):
            raise RuntimeError(f"bad attention_mask shape: {tuple(attention_mask.shape)}")

        if input_ids.dtype != torch.long:
            raise RuntimeError(f"input_ids must be torch.long, got {input_ids.dtype}")
        if labels.dtype != torch.long:
            raise RuntimeError(f"labels must be torch.long, got {labels.dtype}")

        # PAD and MASK should never be labels.
        bad_label_mask = (
            (labels != self.ignore_index)
            & ((labels <= 0) | (labels > self.num_items))
        )
        if bool(bad_label_mask.any()):
            raise RuntimeError(f"labels contain invalid item IDs: {labels.tolist()}")

        # Every real label should correspond to a MASK input.
        supervised_positions = labels != self.ignore_index
        if bool(supervised_positions.any()):
            if not bool((input_ids[supervised_positions] == self.mask_token_id).all()):
                raise RuntimeError(
                    "every supervised label position must have MASK as input"
                )
        else:
            raise RuntimeError("each example should contain at least one masked position")

        # MASK should never appear where attention_mask is 0.
        if bool(((input_ids == self.mask_token_id) & (attention_mask == 0)).any()):
            raise RuntimeError("PAD position was masked")
