"""Trainable multimodal projection layer for Day 15.

This module represents the recommender-side projection/fusion layer.

It lets us test the difference between:

1. Frozen features:
       precomputed text/image/metadata vectors are detached/frozen.
       L_rec updates only this projection + ranker.

2. End-to-end style:
       gradients are allowed to flow into the upstream encoder/features.
       In the toy repo, this is simulated by allowing gradients through the
       input tensors. In a real system, those tensors would be produced by
       an image/text/video encoder.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MultimodalItemProjector(nn.Module):
    """Project text/image/metadata vectors into a recsys item embedding.

    Shapes:
        text:     (B, D)
        image:    (B, D)
        metadata: (B, D)
        returns:  (B, output_dim)
    """

    def __init__(
        self,
        *,
        modality_dim: int,
        output_dim: int,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if modality_dim <= 0:
            raise ValueError("modality_dim must be positive")
        if output_dim <= 0:
            raise ValueError("output_dim must be positive")
        if hidden_dim is not None and hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive when provided")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        input_dim = 3 * modality_dim

        if hidden_dim is None:
            self.net = nn.Linear(input_dim, output_dim)
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )

        self.output_norm = nn.LayerNorm(output_dim)

    def forward(self, text: Tensor, image: Tensor, metadata: Tensor) -> Tensor:
        if text.ndim != 2 or image.ndim != 2 or metadata.ndim != 2:
            raise ValueError("text, image, and metadata must all be 2D tensors")

        if text.shape != image.shape or text.shape != metadata.shape:
            raise ValueError(
                "text, image, and metadata must have the same shape; got "
                f"text={tuple(text.shape)}, image={tuple(image.shape)}, "
                f"metadata={tuple(metadata.shape)}"
            )

        x = torch.cat([text, image, metadata], dim=-1)
        return self.output_norm(self.net(x))