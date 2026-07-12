"""Day 15 semantic / multimodal ranker.

Purpose:
    Compare an ID-only ranker against a ranker that can use synthetic
    multimodal item features and I2I cold-start scores.

This is intentionally small and explicit.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from bootcamp.models.multimodal_projector import MultimodalItemProjector


class Day15SemanticRanker(nn.Module):
    """Tiny pointwise CTR ranker for Day 15.

    Inputs:
        user_ids:          (B,)
        item_ids:          (B,)
        category_ids:      (B,)
        brand_ids:         (B,)
        price_bucket_ids:  (B,)
        text:              (B, D)
        image:             (B, D)
        metadata:          (B, D)
        i2i_score:         (B,)

    Output:
        logits:            (B,)
    """

    def __init__(
        self,
        *,
        num_users: int,
        num_items: int,
        num_categories: int,
        num_brands: int,
        num_price_buckets: int,
        id_emb_dim: int,
        modality_dim: int,
        hidden_dim: int = 64,
        use_basic_features: bool = False,
        use_multimodal: bool = False,
        use_i2i: bool = False,
    ) -> None:
        super().__init__()

        if num_users <= 0:
            raise ValueError("num_users must be positive")
        if num_items <= 0:
            raise ValueError("num_items must be positive")
        if id_emb_dim <= 0:
            raise ValueError("id_emb_dim must be positive")
        if modality_dim <= 0:
            raise ValueError("modality_dim must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        self.use_basic_features = use_basic_features
        self.use_multimodal = use_multimodal
        self.use_i2i = use_i2i

        self.user_emb = nn.Embedding(num_users + 1, id_emb_dim, padding_idx=0)
        self.item_emb = nn.Embedding(num_items + 1, id_emb_dim, padding_idx=0)

        input_dim = 2 * id_emb_dim

        if use_basic_features:
            self.category_emb = nn.Embedding(num_categories, id_emb_dim)
            self.brand_emb = nn.Embedding(num_brands, id_emb_dim)
            self.price_emb = nn.Embedding(num_price_buckets, id_emb_dim)
            input_dim += 3 * id_emb_dim
        else:
            self.category_emb = None
            self.brand_emb = None
            self.price_emb = None

        if use_multimodal:
            self.multimodal_projector = MultimodalItemProjector(
                modality_dim=modality_dim,
                output_dim=id_emb_dim,
                hidden_dim=hidden_dim,
                dropout=0.0,
            )

            # Add semantic item vector and user × semantic interaction.
            input_dim += 2 * id_emb_dim
        else:
            self.multimodal_projector = None

        if use_i2i:
            input_dim += 1

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        *,
        user_ids: Tensor,
        item_ids: Tensor,
        category_ids: Tensor,
        brand_ids: Tensor,
        price_bucket_ids: Tensor,
        text: Tensor | None = None,
        image: Tensor | None = None,
        metadata: Tensor | None = None,
        i2i_score: Tensor | None = None,
    ) -> Tensor:
        if user_ids.ndim != 1 or item_ids.ndim != 1:
            raise ValueError("user_ids and item_ids must be 1D")

        if user_ids.shape != item_ids.shape:
            raise ValueError("user_ids and item_ids must have same shape")

        user = self.user_emb(user_ids)
        item = self.item_emb(item_ids)

        pieces = [user, item]

        if self.use_basic_features:
            if self.category_emb is None or self.brand_emb is None or self.price_emb is None:
                raise RuntimeError("basic feature embeddings were not initialized")

            pieces.extend(
                [
                    self.category_emb(category_ids),
                    self.brand_emb(brand_ids),
                    self.price_emb(price_bucket_ids),
                ]
            )

        if self.use_multimodal:
            if self.multimodal_projector is None:
                raise RuntimeError("multimodal projector was not initialized")
            if text is None or image is None or metadata is None:
                raise ValueError("text, image, and metadata are required when use_multimodal=True")

            semantic_item = self.multimodal_projector(text, image, metadata)
            pieces.append(semantic_item)
            pieces.append(user * semantic_item)

        if self.use_i2i:
            if i2i_score is None:
                raise ValueError("i2i_score is required when use_i2i=True")
            if i2i_score.ndim != 1:
                raise ValueError("i2i_score must be 1D")
            pieces.append(i2i_score.unsqueeze(-1))

        x = torch.cat(pieces, dim=-1)
        return self.mlp(x).squeeze(-1)