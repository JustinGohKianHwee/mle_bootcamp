"""MLP ranker for Day 7.

The ranker is the precision stage after retrieval.

Retrieval:
    cheap broad recall over many items

Ranking:
    more expensive scorer over a smaller candidate set

For now:
- user_id embedding
- item_id embedding
- category embedding
- brand embedding
- price bucket embedding
- concatenate
- MLP
- output one logit per user-item pair
"""

from __future__ import annotations

import torch
from torch import nn


class RankerMLP(nn.Module):
    """Feature-based MLP ranker.

    Inputs:
        user_ids:        (B,)
        item_ids:        (B,)
        category_ids:    (B,)
        brand_ids:       (B,)
        price_bucket_ids:(B,)

    Output:
        logits:          (B,)

    Meaning:
        logits[b] = predicted click/relevance logit for pair b
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_categories: int,
        num_brands: int,
        num_price_buckets: int,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        counts = {
            "num_users": num_users, "num_items": num_items, 
            "num_categories": num_categories, "num_brands": num_brands, 
            "num_price_buckets": num_price_buckets, 
            "embedding_dim": embedding_dim, "hidden_dim": hidden_dim
        }
        for name, value in counts.items():
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")
        
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.num_users = num_users
        self.num_items = num_items
        self.num_categories = num_categories
        self.num_brands = num_brands
        self.num_price_buckets = num_price_buckets
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        # ID embeddings.
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.category_embedding = nn.Embedding(num_categories, embedding_dim)
        self.brand_embedding = nn.Embedding(num_brands, embedding_dim)
        self.price_embedding = nn.Embedding(num_price_buckets, embedding_dim)

        # We concatenate 5 embedding vectors.
        input_dim = 5 * embedding_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize embeddings and linear layers."""
        for module in [self.user_embedding, self.item_embedding, self.category_embedding, self.brand_embedding, self.price_embedding]:
            nn.init.normal_(module.weight,mean=0.0,std=0.01)
        for module in self.mlp:
            if isinstance(module,nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
          

    @staticmethod
    def _check_1d_long_tensor(name: str, x: torch.Tensor) -> None:
        """Validate ID tensors.

        Expected:
            x: torch.LongTensor of shape (B,)
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(x)}")

        if x.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {tuple(x.shape)}")

        if x.dtype != torch.long:
            raise TypeError(f"{name} must have dtype torch.long, got {x.dtype}")

        if x.numel() == 0:
            raise ValueError(f"{name} cannot be empty")

    @staticmethod
    def _check_same_shape(reference_name: str, reference: torch.Tensor, name: str, x: torch.Tensor) -> None:
        """Validate x has same shape as reference."""
        if x.shape != reference.shape:
            raise ValueError(
                f"{name} must have same shape as {reference_name}, "
                f"got {name}={tuple(x.shape)}, {reference_name}={tuple(reference.shape)}"
            )

    def _check_ids_in_range(self, name: str, x: torch.Tensor, upper: int) -> None:
        """Validate integer IDs are in [0, upper - 1]."""
        if torch.any(x < 0):
            raise ValueError(f"{name} contains negative IDs")

        if torch.any(x >= upper):
            raise ValueError(f"{name} contains IDs >= {upper}")

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        category_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        price_bucket_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score user-item-feature rows.

        Returns:
            logits: (B,)
        """
        self._check_1d_long_tensor("user_ids", user_ids)
        self._check_1d_long_tensor("item_ids", item_ids)
        self._check_1d_long_tensor("category_ids", category_ids)
        self._check_1d_long_tensor("brand_ids", brand_ids)
        self._check_1d_long_tensor("price_bucket_ids", price_bucket_ids)

        self._check_same_shape("user_ids", user_ids, "item_ids", item_ids)
        self._check_same_shape("user_ids", user_ids, "category_ids", category_ids)
        self._check_same_shape("user_ids", user_ids, "brand_ids", brand_ids)
        self._check_same_shape("user_ids", user_ids, "price_bucket_ids", price_bucket_ids)

        self._check_ids_in_range("user_ids", user_ids, self.num_users)
        self._check_ids_in_range("item_ids", item_ids, self.num_items)
        self._check_ids_in_range("category_ids", category_ids, self.num_categories)
        self._check_ids_in_range("brand_ids", brand_ids, self.num_brands)
        self._check_ids_in_range("price_bucket_ids", price_bucket_ids, self.num_price_buckets)

        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        category_emb = self.category_embedding(category_ids)
        brand_emb = self.brand_embedding(brand_ids)
        price_emb = self.price_embedding(price_bucket_ids)

        x = torch.cat([user_emb,item_emb,category_emb,brand_emb,price_emb],dim = 1)

        logits_raw = self.mlp(x)
        logits = logits_raw.squeeze(-1)
        return logits