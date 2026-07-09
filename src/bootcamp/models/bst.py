"""BST-style rich history ranker.

Day 13 model skeleton.

Goal:
    Encode a rich fixed-past behavior sequence and score a candidate item.

Input:
    item_ids:         (B, T)
    action_ids:       (B, T)
    category_ids:     (B, T)
    brand_ids:        (B, T)
    price_bucket_ids: (B, T)
    attention_mask:   (B, T)
    candidate_item_id:(B,)

Output:
    logits: (B,)

This is fixed-history candidate scoring, not autoregressive next-item prediction.
"""

from __future__ import annotations

import torch
from torch import nn

from bootcamp.models.transformer import TransformerEncoderBlock


class RichHistoryRanker(nn.Module):
    """BST-style ranker over rich behavior history.

    Each history token is formed by summing parallel feature embeddings:

        token_t =
            item_emb[item_t]
          + action_emb[action_t]
          + category_emb[category_t]
          + brand_emb[brand_t]
          + price_emb[price_t]
          + pos_emb[t]

    Then a transformer encodes the sequence, masked pooling creates a user/history
    vector, and an MLP scores the candidate item.
    """

    def __init__(
        self,
        num_items: int,
        num_actions: int,
        num_categories: int,
        num_brands: int,
        num_price_buckets: int,
        d_model: int,
        max_seq_len: int,
        num_layers: int = 1,
        num_heads: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.0,
        pad_id: int = 0,
        pooling: str = "mean",
    ) -> None:
        super().__init__()

        self.num_items = num_items
        self.num_actions = num_actions
        self.num_categories = num_categories
        self.num_brands = num_brands
        self.num_price_buckets = num_price_buckets
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff if d_ff is not None else 4 * d_model
        self.dropout = dropout
        self.pad_id = pad_id
        self.pooling = pooling

        self._validate_init_args()

        # +1 because real IDs are expected to be 1..num_x and 0 is PAD.
        self.item_embedding = nn.Embedding(
            num_embeddings=num_items + 1,
            embedding_dim=d_model,
            padding_idx=pad_id,
        )
        self.action_embedding = nn.Embedding(
            num_embeddings=num_actions + 1,
            embedding_dim=d_model,
            padding_idx=pad_id,
        )
        self.category_embedding = nn.Embedding(
            num_embeddings=num_categories + 1,
            embedding_dim=d_model,
            padding_idx=pad_id,
        )
        self.brand_embedding = nn.Embedding(
            num_embeddings=num_brands + 1,
            embedding_dim=d_model,
            padding_idx=pad_id,
        )
        self.price_embedding = nn.Embedding(
            num_embeddings=num_price_buckets + 1,
            embedding_dim=d_model,
            padding_idx=pad_id,
        )

        # Positions are 0..T-1. No padding_idx needed because position is added
        # everywhere; masking must handle padded positions later.
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=d_model,
        )

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=self.d_ff,
                    dropout=dropout,
                    causal=False,
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_model)

        # Candidate scoring:
        # concat(history, candidate, history * candidate) => 3 * D
        self.scorer = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def _validate_init_args(self) -> None:
        if self.num_items <= 0:
            raise ValueError("num_items must be positive.")
        if self.num_actions <= 0:
            raise ValueError("num_actions must be positive.")
        if self.num_categories <= 0:
            raise ValueError("num_categories must be positive.")
        if self.num_brands <= 0:
            raise ValueError("num_brands must be positive.")
        if self.num_price_buckets <= 0:
            raise ValueError("num_price_buckets must be positive.")
        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")
        if self.pad_id != 0:
            raise ValueError("Only pad_id=0 is currently supported by this model.")
        if self.pooling not in ("mean", "candidate_attention"):
            raise ValueError(
                "pooling must be 'mean' or 'candidate_attention', "
                f"got {self.pooling!r}."
            )

    def forward(
        self,
        item_ids: torch.Tensor,
        action_ids: torch.Tensor,
        category_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        price_bucket_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_item_id: torch.Tensor,
    ) -> torch.Tensor:
        """Score candidate items.

        Args:
            item_ids:         (B, T)
            action_ids:       (B, T)
            category_ids:     (B, T)
            brand_ids:        (B, T)
            price_bucket_ids: (B, T)
            attention_mask:   (B, T), 1=real token, 0=PAD
            candidate_item_id:(B,)

        Returns:
            logits: (B,)
        """
        self._validate_forward_inputs(
            item_ids=item_ids,
            action_ids=action_ids,
            category_ids=category_ids,
            brand_ids=brand_ids,
            price_bucket_ids=price_bucket_ids,
            attention_mask=attention_mask,
            candidate_item_id=candidate_item_id,
        )

        token_states = self.encode_history(
            item_ids=item_ids,
            action_ids=action_ids,
            category_ids=category_ids,
            brand_ids=brand_ids,
            price_bucket_ids=price_bucket_ids,
            attention_mask=attention_mask,
        )

        y = self.item_embedding(candidate_item_id)

        if self.pooling == "candidate_attention":
            x = self.candidate_attention_pool(
                token_states,
                attention_mask=attention_mask,
                candidate_vec=y,
            )
        else:
            x = self.masked_mean_pool(token_states, attention_mask=attention_mask)

        x_y = x * y

        concat_features = torch.cat([x, y, x_y], dim=-1)
        logits = self.scorer(concat_features).squeeze(-1)

        return logits

    def encode_history(
        self,
        item_ids: torch.Tensor,
        action_ids: torch.Tensor,
        category_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        price_bucket_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode rich behavior tokens.

        Args:
            item_ids:         (B, T)
            action_ids:       (B, T)
            category_ids:     (B, T)
            brand_ids:        (B, T)
            price_bucket_ids: (B, T)

        Returns:
            token_states: (B, T, D)
        """
        position_ids = attention_mask.long().cumsum(dim=1) - 1
        position_ids = position_ids.clamp_min(0)
        x = (
            self.item_embedding(item_ids)
            + self.action_embedding(action_ids)
            + self.category_embedding(category_ids)
            + self.brand_embedding(brand_ids)
            + self.price_embedding(price_bucket_ids)
            + self.position_embedding(position_ids)
        )
        # x shape: (B, T, D)
        x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        for block in self.blocks:
            x = block(x, attention_mask)
        x = self.final_norm(x)
        x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x

    def masked_mean_pool(
        self,
        token_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Mean-pool real history tokens only.

        Args:
            token_states:    (B, T, D)
            attention_mask:  (B, T), 1=real token, 0=PAD

        Returns:
            pooled: (B, D)

        Important:
            Do not average PAD positions.
        """
        mask = attention_mask.unsqueeze(-1).to(token_states.dtype)  # (B, T, 1)
        summed = (token_states * mask).sum(dim=1)                   # (B, D)
        count = mask.sum(dim=1).clamp_min(1.0)                      # (B, 1)
        pooled = summed / count                                     # (B, D)
        return pooled

    def candidate_attention_pool(
        self,
        token_states: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_vec: torch.Tensor,
    ) -> torch.Tensor:
        """DIN/BST-style target attention: pool history *by relevance to the candidate*.

        Instead of averaging all history tokens (which washes out a single
        summary token or a few older tokens), use the candidate embedding as the
        attention query so the model can up-weight the history positions that
        matter for *this* candidate.

        Args:
            token_states:  (B, T, D)   -- encoded history tokens
            attention_mask:(B, T)      -- 1=real token, 0=PAD
            candidate_vec: (B, D)      -- candidate item embedding (the query)

        Returns:
            pooled: (B, D)

        Numerical note:
            Every example has >= 1 real token (min_history_len >= 1), so no row
            is fully masked and softmax never sees an all -inf row.
        """
        query = candidate_vec.unsqueeze(1)                          # (B, 1, D)
        scores = (token_states * query).sum(dim=-1)                 # (B, T)
        scores = scores / (self.d_model ** 0.5)

        block = attention_mask == 0                                 # (B, T)
        scores = scores.masked_fill(block, torch.finfo(scores.dtype).min)

        weights = torch.softmax(scores, dim=1).unsqueeze(-1)        # (B, T, 1)
        pooled = (token_states * weights).sum(dim=1)                # (B, D)
        return pooled

    def _validate_forward_inputs(
        self,
        item_ids: torch.Tensor,
        action_ids: torch.Tensor,
        category_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        price_bucket_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_item_id: torch.Tensor,
    ) -> None:
        sequence_tensors = {
            "item_ids": item_ids,
            "action_ids": action_ids,
            "category_ids": category_ids,
            "brand_ids": brand_ids,
            "price_bucket_ids": price_bucket_ids,
            "attention_mask": attention_mask,
        }

        if item_ids.ndim != 2:
            raise ValueError(f"item_ids must have shape (B, T), got {item_ids.shape}")

        batch_size, seq_len = item_ids.shape

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}."
            )

        for name, tensor in sequence_tensors.items():
            if tensor.shape != (batch_size, seq_len):
                raise ValueError(
                    f"{name} must have shape {(batch_size, seq_len)}, got {tensor.shape}"
                )

        if candidate_item_id.shape != (batch_size,):
            raise ValueError(
                f"candidate_item_id must have shape ({batch_size},), "
                f"got {candidate_item_id.shape}"
            )

        for name, tensor in sequence_tensors.items():
            if tensor.dtype != torch.long:
                raise ValueError(f"{name} must be torch.long.")

        if candidate_item_id.dtype != torch.long:
            raise ValueError("candidate_item_id must be torch.long.")

        if not torch.all((attention_mask == 0) | (attention_mask == 1)):
            raise ValueError("attention_mask must be binary 0/1.")

        # Basic ID range checks. These catch common embedding-index bugs early.
        self._check_id_range("item_ids", item_ids, upper=self.num_items)
        self._check_id_range("action_ids", action_ids, upper=self.num_actions)
        self._check_id_range("category_ids", category_ids, upper=self.num_categories)
        self._check_id_range("brand_ids", brand_ids, upper=self.num_brands)
        self._check_id_range(
            "price_bucket_ids",
            price_bucket_ids,
            upper=self.num_price_buckets,
        )
        self._check_id_range(
            "candidate_item_id",
            candidate_item_id,
            upper=self.num_items,
            allow_pad=False,
        )

    def _check_id_range(
        self,
        name: str,
        tensor: torch.Tensor,
        upper: int,
        allow_pad: bool = True,
    ) -> None:
        min_allowed = self.pad_id if allow_pad else 1

        if torch.any(tensor < min_allowed):
            raise ValueError(
                f"{name} has IDs below {min_allowed}; got min {int(tensor.min().item())}."
            )

        if torch.any(tensor > upper):
            raise ValueError(
                f"{name} has IDs above {upper}; got max {int(tensor.max().item())}."
            )