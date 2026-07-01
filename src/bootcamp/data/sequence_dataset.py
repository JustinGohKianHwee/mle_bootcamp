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




class MaskedItemDataset:
    """Masked-item (Cloze) dataset (BERT4Rec-style).

    Randomly masks positions in the sequence; the model predicts the masked items using
    bidirectional context.

    TODO(Day 5): implement masking strategy (mask ratio, special [MASK] id) + targets.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 5): implement MaskedItemDataset")
