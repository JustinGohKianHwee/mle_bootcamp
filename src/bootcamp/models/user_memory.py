"""User memory modules for Day 14.

Day 14 goal:
- Keep recent history and durable user memory separate.
- Let the candidate item query memory slots.
- Avoid NaNs for users with no memory.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class CandidateMemoryRead(nn.Module):
    """Candidate-conditioned attention over user memory slots.

    Args:
        dim: Embedding dimension D.
        dropout: Dropout probability applied to attention weights.

    Shapes:
        candidate_emb: (B, D)
        memory_slots:  (B, S, D)
        memory_mask:   (B, S), bool, True means valid slot

    Returns:
        memory_repr:   (B, D)
        attn_weights:  (B, S)
    """

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.dim = dim
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        candidate_emb: torch.Tensor,
        memory_slots: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if candidate_emb.ndim != 2:
            raise ValueError(
                f"candidate_emb must have shape (B, D), got {tuple(candidate_emb.shape)}"
            )

        if memory_slots.ndim != 3:
            raise ValueError(
                f"memory_slots must have shape (B, S, D), got {tuple(memory_slots.shape)}"
            )

        if memory_mask.ndim != 2:
            raise ValueError(
                f"memory_mask must have shape (B, S), got {tuple(memory_mask.shape)}"
            )

        batch_size, candidate_dim = candidate_emb.shape
        memory_batch_size, num_slots, memory_dim = memory_slots.shape
        mask_batch_size, mask_num_slots = memory_mask.shape

        if candidate_dim != self.dim:
            raise ValueError(
                f"candidate_emb last dim must equal dim={self.dim}, got {candidate_dim}"
            )

        if memory_dim != self.dim:
            raise ValueError(
                f"memory_slots last dim must equal dim={self.dim}, got {memory_dim}"
            )

        if memory_batch_size != batch_size:
            raise ValueError(
                "candidate_emb and memory_slots must have the same batch size: "
                f"got {batch_size} and {memory_batch_size}"
            )

        if mask_batch_size != batch_size:
            raise ValueError(
                "candidate_emb and memory_mask must have the same batch size: "
                f"got {batch_size} and {mask_batch_size}"
            )

        if mask_num_slots != num_slots:
            raise ValueError(
                "memory_mask and memory_slots must have the same number of slots: "
                f"got {mask_num_slots} and {num_slots}"
            )

        if memory_mask.dtype != torch.bool:
            raise ValueError(f"memory_mask must be bool, got {memory_mask.dtype}")

        if candidate_emb.device != memory_slots.device:
            raise ValueError(
                "candidate_emb and memory_slots must be on the same device: "
                f"got {candidate_emb.device} and {memory_slots.device}"
            )

        if memory_mask.device != memory_slots.device:
            raise ValueError(
                "memory_mask and memory_slots must be on the same device: "
                f"got {memory_mask.device} and {memory_slots.device}"
            )

        # scores: (B, S)
        scores = (candidate_emb.unsqueeze(1) * memory_slots).sum(dim=-1) / (self.dim ** 0.5)

        has_memory = memory_mask.any(dim=-1) #track who has memory
        safe_mask = memory_mask | (~has_memory).unsqueeze(-1) #True for positions with memory & for users with no memory
        masked_scores = scores.masked_fill(~safe_mask, float("-inf")) #fill positions for users with memory but not in that position
        attn_weights = torch.softmax(masked_scores, dim = -1) # softmax over memory slots for users with memory.
        attn_weights = torch.where(has_memory.unsqueeze(-1), attn_weights, 0.0) #zero out attention weights for users with no memory. 
        attn_weights = self.dropout(attn_weights)

        # (B, 1, S) @ (B, S, D) -> (B, 1, D) -> (B, D)
        memory_repr = torch.bmm(attn_weights.unsqueeze(1), memory_slots).squeeze(1)

        return memory_repr, attn_weights