"""Two-tower retrieval model for Day 7.

Manual-first goal:
- You fill in the core retrieval math.
- Simple validation/helpers are provided so you can focus on the model logic.
"""

from __future__ import annotations

import torch
from torch import nn


class TwoTowerRetrieval(nn.Module):
    """Simple two-tower retrieval model.

    user_ids: (B,)
    item_ids: (B,)

    User tower:
        user_ids -> user_emb: (B, D)

    Item tower:
        item_ids -> item_emb: (B, D)

    Scores:
        matched-pair forward: (B,)
        in-batch logits:      (B, B)
        all-item scores:      (B, num_items)
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()

        if num_users <= 0:
            raise ValueError(f"num_users must be > 0, got {num_users}")
        if num_items <= 0:
            raise ValueError(f"num_items must be > 0, got {num_items}")
        if embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be > 0, got {embedding_dim}")
        if init_std <= 0:
            raise ValueError(f"init_std must be > 0, got {init_std}")

        if padding_idx is not None:
            if padding_idx < 0:
                raise ValueError(f"padding_idx must be >= 0, got {padding_idx}")
            if padding_idx >= min(num_users, num_items):
                raise ValueError(
                    "For this simple shared-padding setup, padding_idx must be valid "
                    f"for both user and item embeddings. Got padding_idx={padding_idx}, "
                    f"num_users={num_users}, num_items={num_items}."
                )

        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.init_std = init_std

        self.user_embedding = nn.Embedding(
            num_embeddings=num_users,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )

        self.item_embedding = nn.Embedding(
            num_embeddings=num_items,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize user/item embeddings with small random values."""
        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=self.init_std)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=self.init_std)

        # Keep padding row exactly zero if padding is used.
        if self.padding_idx is not None:
            with torch.no_grad():
                self.user_embedding.weight[self.padding_idx].zero_()
                self.item_embedding.weight[self.padding_idx].zero_()

    @staticmethod
    def _check_1d_long_tensor(name: str, x: torch.Tensor) -> None:
        """Validate ID tensors.

        Expected:
            x: torch.LongTensor of shape (B,)
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(x)}")

        if x.ndim != 1:
            raise ValueError(f"{name} must be 1D with shape (B,), got shape {tuple(x.shape)}")

        if x.dtype != torch.long:
            raise TypeError(f"{name} must have dtype torch.long, got {x.dtype}")

    @staticmethod
    def _check_same_shape(
        name_a: str,
        a: torch.Tensor,
        name_b: str,
        b: torch.Tensor,
    ) -> None:
        """Validate two tensors have identical shape."""
        if a.shape != b.shape:
            raise ValueError(
                f"{name_a} and {name_b} must have the same shape, "
                f"got {name_a}={tuple(a.shape)}, {name_b}={tuple(b.shape)}"
            )

    def _check_user_ids(self, user_ids: torch.Tensor) -> None:
        """Validate user IDs are 1D long IDs in range."""
        self._check_1d_long_tensor("user_ids", user_ids)

        if user_ids.numel() == 0:
            raise ValueError("user_ids cannot be empty")

        if torch.any(user_ids < 0):
            raise ValueError("user_ids contains negative IDs")

        if torch.any(user_ids >= self.num_users):
            raise ValueError(
                f"user_ids contains IDs >= num_users={self.num_users}"
            )

    def _check_item_ids(self, item_ids: torch.Tensor) -> None:
        """Validate item IDs are 1D long IDs in range."""
        self._check_1d_long_tensor("item_ids", item_ids)

        if item_ids.numel() == 0:
            raise ValueError("item_ids cannot be empty")

        if torch.any(item_ids < 0):
            raise ValueError("item_ids contains negative IDs")

        if torch.any(item_ids >= self.num_items):
            raise ValueError(
                f"item_ids contains IDs >= num_items={self.num_items}"
            )

    def encode_users(self, user_ids: torch.Tensor) -> torch.Tensor:
        """Encode user IDs.

        Parameters
        ----------
        user_ids:
            Shape: (B,)

        Returns
        -------
        user_emb:
            Shape: (B, D)
        """
        self._check_user_ids(user_ids)

        encoded_users = self.user_embedding(user_ids)
        return encoded_users

    def encode_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Encode item IDs.

        Parameters
        ----------
        item_ids:
            Shape: (B,)

        Returns
        -------
        item_emb:
            Shape: (B, D)
        """
        self._check_item_ids(item_ids)

        encoded_items = self.item_embedding(item_ids)
        return encoded_items

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """Score matched user-item pairs.

        Scores:
            user_ids[i] with item_ids[i]

        Parameters
        ----------
        user_ids:
            Shape: (B,)
        item_ids:
            Shape: (B,)

        Returns
        -------
        scores:
            Shape: (B,)
        """
        self._check_user_ids(user_ids)
        self._check_item_ids(item_ids)
        self._check_same_shape("user_ids", user_ids, "item_ids", item_ids)
        user_embs = self.encode_users(user_ids)
        item_embs = self.encode_items(item_ids)

        scores = torch.einsum("bd,bd ->b", user_embs,item_embs)
        return scores

    def full_logits(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """Compute in-batch retrieval logits.

        Scores every user against every item in the current batch.

        Parameters
        ----------
        user_ids:
            Shape: (B,)
        item_ids:
            Shape: (B,)

        Returns
        -------
        logits:
            Shape: (B, B)

        Convention:
            logits[i, j] = score(user_i, item_j)

        Training:
            labels = torch.arange(B, device=logits.device)
            loss = F.cross_entropy(logits, labels)
        """
        self._check_user_ids(user_ids)
        self._check_item_ids(item_ids)
        self._check_same_shape("user_ids", user_ids, "item_ids", item_ids)

        user_embs = self.encode_users(user_ids)
        item_embs = self.encode_items(item_ids)

        scores = torch.einsum("bd,cd ->bc", user_embs,item_embs)
        return scores

    @torch.no_grad()
    def score_all_items(self, user_ids: torch.Tensor) -> torch.Tensor:
        """Brute-force score each user against every item.

        Parameters
        ----------
        user_ids:
            Shape: (B,)

        Returns
        -------
        scores:
            Shape: (B, num_items)

        Notes
        -----
        This is fine for Day 7.
        Production systems would usually use ANN search instead of scoring all items.
        """
        self._check_user_ids(user_ids)

        user_embs = self.encode_users(user_ids)
        all_item_emb = self.item_embedding.weight
        scores = torch.einsum("bd,cd ->bc", user_embs,all_item_emb)
        return scores