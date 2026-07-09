"""Memory-augmented ranker for Day 14.

Day 14 model idea:
- recent history captures short-term/current intent
- memory history captures older durable preference
- candidate item queries both
- final scorer combines candidate, recent read, and memory read

Manual-first rule:
Core embedding/read/scoring logic is intentionally left as TODOs.
"""

from __future__ import annotations

import torch
from torch import nn

from bootcamp.models.user_memory import CandidateMemoryRead


class UserMemoryRanker(nn.Module):
    """Memory-augmented candidate ranker.

    Shapes:
        recent_*:          (B, T)
        recent_mask:       (B, T), bool
        memory_*:          (B, S)
        memory_mask:       (B, S), bool
        candidate_*:       (B,)

    Returns:
        logits:            (B,)
    """

    def __init__(
        self,
        num_items: int,
        num_actions: int,
        num_categories: int,
        num_brands: int,
        num_price_buckets: int,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if num_items <= 0:
            raise ValueError("num_items must be positive")
        if num_actions <= 0:
            raise ValueError("num_actions must be positive")
        if num_categories <= 0:
            raise ValueError("num_categories must be positive")
        if num_brands <= 0:
            raise ValueError("num_brands must be positive")
        if num_price_buckets <= 0:
            raise ValueError("num_price_buckets must be positive")
        if dim <= 0:
            raise ValueError("dim must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.num_items = num_items
        self.num_actions = num_actions
        self.num_categories = num_categories
        self.num_brands = num_brands
        self.num_price_buckets = num_price_buckets
        self.dim = dim
        self.hidden_dim = hidden_dim

        # PAD id = 0. Real ids should be positive.
        self.item_embedding = nn.Embedding(num_items + 1, dim, padding_idx=0)
        self.action_embedding = nn.Embedding(num_actions + 1, dim, padding_idx=0)
        self.category_embedding = nn.Embedding(num_categories + 1, dim, padding_idx=0)
        self.brand_embedding = nn.Embedding(num_brands + 1, dim, padding_idx=0)
        self.price_embedding = nn.Embedding(num_price_buckets + 1, dim, padding_idx=0)

        self.memory_read = CandidateMemoryRead(dim=dim, dropout=dropout)

        # Input pieces:
        # candidate_repr
        # recent_repr
        # memory_repr
        # candidate_repr * recent_repr
        # candidate_repr * memory_repr
        scorer_input_dim = 5 * dim

        self.scorer = nn.Sequential(
            nn.Linear(scorer_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        recent_item_ids: torch.Tensor,
        recent_action_ids: torch.Tensor,
        recent_category_ids: torch.Tensor,
        recent_brand_ids: torch.Tensor,
        recent_price_ids: torch.Tensor,
        recent_mask: torch.Tensor,
        memory_item_ids: torch.Tensor,
        memory_action_ids: torch.Tensor,
        memory_category_ids: torch.Tensor,
        memory_brand_ids: torch.Tensor,
        memory_price_ids: torch.Tensor,
        memory_mask: torch.Tensor,
        candidate_item_id: torch.Tensor,
        candidate_category_id: torch.Tensor,
        candidate_brand_id: torch.Tensor,
        candidate_price_id: torch.Tensor,
    ) -> torch.Tensor:
        """Score candidate items.

        Returns:
            logits: FloatTensor of shape (B,)
        """
        self._validate_forward_inputs(
            recent_item_ids=recent_item_ids,
            recent_action_ids=recent_action_ids,
            recent_category_ids=recent_category_ids,
            recent_brand_ids=recent_brand_ids,
            recent_price_ids=recent_price_ids,
            recent_mask=recent_mask,
            memory_item_ids=memory_item_ids,
            memory_action_ids=memory_action_ids,
            memory_category_ids=memory_category_ids,
            memory_brand_ids=memory_brand_ids,
            memory_price_ids=memory_price_ids,
            memory_mask=memory_mask,
            candidate_item_id=candidate_item_id,
            candidate_category_id=candidate_category_id,
            candidate_brand_id=candidate_brand_id,
            candidate_price_id=candidate_price_id,
        )
        # recent_tokens: (B, T, D)
        recent_tokens = self._embed_behavior_tokens(
            item_ids=recent_item_ids,
            action_ids=recent_action_ids,
            category_ids=recent_category_ids,
            brand_ids=recent_brand_ids,
            price_ids=recent_price_ids,
            mask=recent_mask,
        )

        # memory_tokens: (B, S, D)
        memory_tokens = self._embed_behavior_tokens(
            item_ids=memory_item_ids,
            action_ids=memory_action_ids,
            category_ids=memory_category_ids,
            brand_ids=memory_brand_ids,
            price_ids=memory_price_ids,
            mask=memory_mask,
        )

        # 3. Embed candidate -> (B, D)
        candidate_repr = self._embed_candidate(
            candidate_item_id=candidate_item_id,
            candidate_category_id=candidate_category_id,
            candidate_brand_id=candidate_brand_id,
            candidate_price_id=candidate_price_id,
        )

        # 1. Compute candidate-to-history scores.
        # candidate_repr.unsqueeze(1): (B, 1, D)
        # history_tokens:              (B, T, D)
        # scores:                      (B, T)
        recent_repr, _recent_attn = self.candidate_attention_pool(
            candidate_repr=candidate_repr,
            history_tokens=recent_tokens,
            history_mask=recent_mask,
        )

        # 5. Candidate reads memory slots:
        #       memory_repr: (B, D)
        memory_repr, _memory_attn = self.memory_read(
            candidate_emb=candidate_repr,
            memory_slots=memory_tokens,
            memory_mask=memory_mask,
        )
        # 6. Concatenate:
        #       [candidate_repr,
        #        recent_repr,
        #        memory_repr,
        #        candidate_repr * recent_repr,
        #        candidate_repr * memory_repr]
        features = torch.cat(
            [
                candidate_repr,
                recent_repr,
                memory_repr,
                candidate_repr * recent_repr,
                candidate_repr * memory_repr,
            ],
            dim=-1,
        )

        # 7. Score with self.scorer and return logits of shape (B,).
        logits = self.scorer(features).squeeze(-1)
        return logits

    def _embed_behavior_tokens(
        self,
        item_ids: torch.Tensor,
        action_ids: torch.Tensor,
        category_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        price_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Embed behavior tokens.

        Shapes:
            item/action/category/brand/price ids: (B, L)
            mask:                                (B, L), bool

        Returns:
            tokens:                              (B, L, D)

        """
        self._validate_sequence_field_group(
            name="behavior",
            item_ids=item_ids,
            action_ids=action_ids,
            category_ids=category_ids,
            brand_ids=brand_ids,
            price_ids=price_ids,
            mask=mask,
        )

        tokens = (
            self.item_embedding(item_ids) +
            self.action_embedding(action_ids) +
            self.category_embedding(category_ids) +
            self.brand_embedding(brand_ids) +
            self.price_embedding(price_ids)
        ) #(B,L,D)

        tokens = tokens * mask.unsqueeze(-1).to(tokens.dtype)

        return tokens



    def _embed_candidate(
        self,
        candidate_item_id: torch.Tensor,
        candidate_category_id: torch.Tensor,
        candidate_brand_id: torch.Tensor,
        candidate_price_id: torch.Tensor,
    ) -> torch.Tensor:
        """Embed candidate item.

        Shapes:
            candidate_*: (B,)

        Returns:
            candidate_repr: (B, D)

        """
        self._validate_candidate_fields(
            candidate_item_id=candidate_item_id,
            candidate_category_id=candidate_category_id,
            candidate_brand_id=candidate_brand_id,
            candidate_price_id=candidate_price_id,
        )
        token = (
            self.item_embedding(candidate_item_id) +
            self.category_embedding(candidate_category_id) +
            self.brand_embedding(candidate_brand_id) +
            self.price_embedding(candidate_price_id)
        )

        return token

    def candidate_attention_pool(
        self,
        candidate_repr: torch.Tensor,
        history_tokens: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Candidate-conditioned attention over recent history tokens.

        Shapes:
            candidate_repr: (B, D)
            history_tokens: (B, T, D)
            history_mask:   (B, T), bool

        Returns:
            history_repr:   (B, D)
            attn_weights:   (B, T)

        """
        self._validate_read_inputs(
            name="candidate_attention_pool",
            candidate_repr=candidate_repr,
            tokens=history_tokens,
            mask=history_mask,
        )
        scores = (candidate_repr.unsqueeze(1) * history_tokens).sum(dim=-1) / (self.dim ** 0.5)
        has_history = history_mask.any(dim=-1)
        safe_mask = history_mask | (~has_history).unsqueeze(-1)
        masked_scores = scores.masked_fill(~safe_mask, float("-inf"))
        attn_weights = torch.softmax(masked_scores, dim = -1)
        attn_weights = torch.where(has_history.unsqueeze(-1), attn_weights, 0.0) 
        history_repr = torch.bmm(attn_weights.unsqueeze(1), history_tokens).squeeze(1)

        return history_repr, attn_weights

    def _validate_forward_inputs(
        self,
        *,
        recent_item_ids: torch.Tensor,
        recent_action_ids: torch.Tensor,
        recent_category_ids: torch.Tensor,
        recent_brand_ids: torch.Tensor,
        recent_price_ids: torch.Tensor,
        recent_mask: torch.Tensor,
        memory_item_ids: torch.Tensor,
        memory_action_ids: torch.Tensor,
        memory_category_ids: torch.Tensor,
        memory_brand_ids: torch.Tensor,
        memory_price_ids: torch.Tensor,
        memory_mask: torch.Tensor,
        candidate_item_id: torch.Tensor,
        candidate_category_id: torch.Tensor,
        candidate_brand_id: torch.Tensor,
        candidate_price_id: torch.Tensor,
    ) -> None:
        self._validate_sequence_field_group(
            name="recent",
            item_ids=recent_item_ids,
            action_ids=recent_action_ids,
            category_ids=recent_category_ids,
            brand_ids=recent_brand_ids,
            price_ids=recent_price_ids,
            mask=recent_mask,
        )

        self._validate_sequence_field_group(
            name="memory",
            item_ids=memory_item_ids,
            action_ids=memory_action_ids,
            category_ids=memory_category_ids,
            brand_ids=memory_brand_ids,
            price_ids=memory_price_ids,
            mask=memory_mask,
        )

        self._validate_candidate_fields(
            candidate_item_id=candidate_item_id,
            candidate_category_id=candidate_category_id,
            candidate_brand_id=candidate_brand_id,
            candidate_price_id=candidate_price_id,
        )

        batch_size = recent_item_ids.shape[0]

        if memory_item_ids.shape[0] != batch_size:
            raise ValueError(
                "recent and memory batch sizes must match: "
                f"got {batch_size} and {memory_item_ids.shape[0]}"
            )

        if candidate_item_id.shape[0] != batch_size:
            raise ValueError(
                "candidate batch size must match recent batch size: "
                f"got {candidate_item_id.shape[0]} and {batch_size}"
            )

        devices = {
            recent_item_ids.device,
            recent_action_ids.device,
            recent_category_ids.device,
            recent_brand_ids.device,
            recent_price_ids.device,
            recent_mask.device,
            memory_item_ids.device,
            memory_action_ids.device,
            memory_category_ids.device,
            memory_brand_ids.device,
            memory_price_ids.device,
            memory_mask.device,
            candidate_item_id.device,
            candidate_category_id.device,
            candidate_brand_id.device,
            candidate_price_id.device,
        }
        if len(devices) != 1:
            raise ValueError("all input tensors must be on the same device")

    def _validate_sequence_field_group(
        self,
        *,
        name: str,
        item_ids: torch.Tensor,
        action_ids: torch.Tensor,
        category_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        price_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        tensors = {
            "item_ids": item_ids,
            "action_ids": action_ids,
            "category_ids": category_ids,
            "brand_ids": brand_ids,
            "price_ids": price_ids,
            "mask": mask,
        }

        for field_name, tensor in tensors.items():
            if tensor.ndim != 2:
                raise ValueError(
                    f"{name}_{field_name} must have shape (B, L), "
                    f"got {tuple(tensor.shape)}"
                )

        expected_shape = item_ids.shape

        for field_name, tensor in tensors.items():
            if tensor.shape != expected_shape:
                raise ValueError(
                    f"all {name} sequence fields must have the same shape; "
                    f"{name}_item_ids has {tuple(expected_shape)}, "
                    f"but {name}_{field_name} has {tuple(tensor.shape)}"
                )

        for field_name, tensor in tensors.items():
            if field_name == "mask":
                continue
            if tensor.dtype != torch.long:
                raise ValueError(
                    f"{name}_{field_name} must have dtype torch.long, got {tensor.dtype}"
                )

        if mask.dtype != torch.bool:
            raise ValueError(f"{name}_mask must have dtype torch.bool, got {mask.dtype}")

        self._validate_id_range(name=f"{name}_item_ids", tensor=item_ids, max_id=self.num_items)
        self._validate_id_range(name=f"{name}_action_ids", tensor=action_ids, max_id=self.num_actions)
        self._validate_id_range(
            name=f"{name}_category_ids",
            tensor=category_ids,
            max_id=self.num_categories,
        )
        self._validate_id_range(name=f"{name}_brand_ids", tensor=brand_ids, max_id=self.num_brands)
        self._validate_id_range(
            name=f"{name}_price_ids",
            tensor=price_ids,
            max_id=self.num_price_buckets,
        )

    def _validate_candidate_fields(
        self,
        *,
        candidate_item_id: torch.Tensor,
        candidate_category_id: torch.Tensor,
        candidate_brand_id: torch.Tensor,
        candidate_price_id: torch.Tensor,
    ) -> None:
        fields = {
            "candidate_item_id": candidate_item_id,
            "candidate_category_id": candidate_category_id,
            "candidate_brand_id": candidate_brand_id,
            "candidate_price_id": candidate_price_id,
        }

        for name, tensor in fields.items():
            if tensor.ndim != 1:
                raise ValueError(f"{name} must have shape (B,), got {tuple(tensor.shape)}")
            if tensor.dtype != torch.long:
                raise ValueError(f"{name} must have dtype torch.long, got {tensor.dtype}")

        batch_size = candidate_item_id.shape[0]
        for name, tensor in fields.items():
            if tensor.shape[0] != batch_size:
                raise ValueError(
                    "all candidate fields must have the same batch size; "
                    f"candidate_item_id has {batch_size}, but {name} has {tensor.shape[0]}"
                )

        self._validate_id_range(
            name="candidate_item_id",
            tensor=candidate_item_id,
            max_id=self.num_items,
            allow_zero=False,
        )
        self._validate_id_range(
            name="candidate_category_id",
            tensor=candidate_category_id,
            max_id=self.num_categories,
            allow_zero=False,
        )
        self._validate_id_range(
            name="candidate_brand_id",
            tensor=candidate_brand_id,
            max_id=self.num_brands,
            allow_zero=False,
        )
        self._validate_id_range(
            name="candidate_price_id",
            tensor=candidate_price_id,
            max_id=self.num_price_buckets,
            allow_zero=False,
        )

    def _validate_read_inputs(
        self,
        *,
        name: str,
        candidate_repr: torch.Tensor,
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        if candidate_repr.ndim != 2:
            raise ValueError(
                f"{name}: candidate_repr must have shape (B, D), "
                f"got {tuple(candidate_repr.shape)}"
            )
        if tokens.ndim != 3:
            raise ValueError(
                f"{name}: tokens must have shape (B, L, D), got {tuple(tokens.shape)}"
            )
        if mask.ndim != 2:
            raise ValueError(f"{name}: mask must have shape (B, L), got {tuple(mask.shape)}")

        batch_size, dim = candidate_repr.shape
        token_batch_size, seq_len, token_dim = tokens.shape

        if dim != self.dim:
            raise ValueError(
                f"{name}: candidate_repr last dim must equal dim={self.dim}, got {dim}"
            )
        if token_dim != self.dim:
            raise ValueError(f"{name}: tokens last dim must equal dim={self.dim}, got {token_dim}")
        if token_batch_size != batch_size:
            raise ValueError(
                f"{name}: candidate_repr and tokens batch sizes must match: "
                f"got {batch_size} and {token_batch_size}"
            )
        if mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"{name}: mask must have shape {(batch_size, seq_len)}, "
                f"got {tuple(mask.shape)}"
            )
        if mask.dtype != torch.bool:
            raise ValueError(f"{name}: mask must have dtype torch.bool, got {mask.dtype}")

        if candidate_repr.device != tokens.device or mask.device != tokens.device:
            raise ValueError(f"{name}: candidate_repr, tokens, and mask must share device")

    def _validate_id_range(
        self,
        *,
        name: str,
        tensor: torch.Tensor,
        max_id: int,
        allow_zero: bool = True,
    ) -> None:
        min_allowed = 0 if allow_zero else 1

        if tensor.numel() == 0:
            return

        min_value = int(tensor.min().item())
        max_value = int(tensor.max().item())

        if min_value < min_allowed or max_value > max_id:
            raise ValueError(
                f"{name} ids must be in [{min_allowed}, {max_id}], "
                f"got min={min_value}, max={max_value}"
            )