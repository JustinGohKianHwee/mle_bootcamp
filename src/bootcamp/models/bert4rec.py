from __future__ import annotations

import torch
from torch import nn

from bootcamp.models.transformer import TransformerEncoderBlock


class BERT4Rec(nn.Module):
    """
    Minimal BERT4Rec-style masked-item model.

    Input:
        input_ids: (B, T)

    Output:
        logits: (B, T, vocab_size)

    Token conventions:
        0 = PAD
        1..num_items = item IDs
        num_items + 1 = MASK
    """

    def __init__(
        self,
        *,
        num_items: int,
        max_seq_len: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        mask_token_id: int | None = None,
    ) -> None:
        super().__init__()

        if num_items <= 0:
            raise ValueError(f"num_items must be positive, got {num_items}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by num_heads={num_heads}"
            )
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if pad_token_id != 0:
            raise ValueError("This bootcamp repo assumes pad_token_id == 0")

        self.num_items = num_items
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id if mask_token_id is not None else num_items + 1

        if self.mask_token_id <= num_items:
            raise ValueError("mask_token_id must be outside item ID range")

        # Vocab includes:
        # 0 PAD, 1..num_items real items, mask_token_id.
        # If mask_token_id == num_items + 1, vocab_size = num_items + 2.
        self.vocab_size = max(num_items + 1, self.mask_token_id + 1)

        self.item_embedding = nn.Embedding(
            self.vocab_size,
            d_model,
            padding_idx=pad_token_id,
        )
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        hidden_ff = d_ff if d_ff is not None else 4 * d_model

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=hidden_ff,
                    dropout=dropout,
                    causal=False,  # Important: BERT4Rec is bidirectional.
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, self.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (B, T)
            attention_mask: optional (B, T), 1 for real/MASK token, 0 for PAD

        Returns:
            logits: (B, T, vocab_size)
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must have shape (B, T), got {tuple(input_ids.shape)}")

        batch_size, seq_len = input_ids.shape

        if seq_len == 0:
          raise ValueError("seq_len must be positive")

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}"
            )

        if input_ids.dtype != torch.long:
            raise TypeError(f"input_ids must be torch.long, got {input_ids.dtype}")

        if int(input_ids.min()) < 0:
            raise ValueError("input_ids must be non-negative")
        if int(input_ids.max()) >= self.vocab_size:
            raise ValueError(
                f"input_ids contains token >= vocab_size={self.vocab_size}"
            )

        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token_id).long()
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} must match "
                    f"input_ids shape {tuple(input_ids.shape)}"
                )
            attention_mask = attention_mask.to(device=input_ids.device)
        if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
          raise ValueError("attention_mask must contain only 0/1 values")

        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.item_embedding(input_ids) + self.position_embedding(positions.unsqueeze(0).expand(batch_size, seq_len))

        x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        for block in self.blocks:
            x = block(x, attention_mask = attention_mask)

        x = self.final_norm(x)

        x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        logits = self.output(x)

        if logits.shape != (batch_size, seq_len, self.vocab_size):
            raise RuntimeError(
                f"bad logits shape: expected {(batch_size, seq_len, self.vocab_size)}, "
                f"got {tuple(logits.shape)}"
            )

        return logits