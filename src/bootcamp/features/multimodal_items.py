"""Synthetic multimodal item features for Day 15.

This is NOT a real image/text/video encoder.

The goal is to simulate the recsys situation:

    true latent item semantics
        ├── influence user behavior generation elsewhere
        ├── produce noisy text-like features
        ├── produce noisy image-like features
        └── produce noisy metadata-like features

Important leakage rule:
    This module must not consume labels, clicks, purchases, user preferences,
    future interactions, or evaluation targets.

It only uses item-side information:
    item_id, category_id, brand_id, price_bucket_id

That keeps the experiment honest.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class MultimodalItemFeatureBatch:
    """Container for synthetic item-side multimodal features.

    Shapes:
        item_ids: (N,)
        text:     (N, D)
        image:    (N, D)
        metadata: (N, D)
        fused:    (N, D)

    `fused` is a simple frozen-style average of the synthetic modalities.
    A trainable recommender-side projection can be added separately.
    """

    item_ids: Tensor
    text: Tensor
    image: Tensor
    metadata: Tensor
    fused: Tensor

    def __post_init__(self) -> None:
        if self.item_ids.ndim != 1:
            raise ValueError(f"item_ids must be 1D, got {tuple(self.item_ids.shape)}")

        n = self.item_ids.shape[0]
        for name in ("text", "image", "metadata", "fused"):
            value = getattr(self, name)
            if value.ndim != 2:
                raise ValueError(f"{name} must be 2D, got {tuple(value.shape)}")
            if value.shape[0] != n:
                raise ValueError(
                    f"{name} first dimension must match item_ids length: "
                    f"{value.shape[0]} != {n}"
                )

        d = self.text.shape[1]
        if self.image.shape[1] != d or self.metadata.shape[1] != d or self.fused.shape[1] != d:
            raise ValueError("text, image, metadata, and fused must share embedding dim")


def _as_1d_long_tensor(values: Sequence[int] | Tensor, *, name: str) -> Tensor:
    tensor = torch.as_tensor(values, dtype=torch.long)
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be 1D, got {tuple(tensor.shape)}")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    if torch.any(tensor < 0):
        raise ValueError(f"{name} must be non-negative")
    return tensor


def l2_normalize(x: Tensor, *, eps: float = 1e-12) -> Tensor:
    """L2-normalize vectors along the final dimension.

    Shape:
        x: (..., D)
        returns: (..., D)
    """

    if x.shape[-1] <= 0:
        raise ValueError("cannot normalize empty final dimension")
    norm = x.norm(dim=-1, keepdim=True).clamp_min(eps)
    return x / norm


def _randn(generator: torch.Generator, *shape: int) -> Tensor:
    return torch.randn(*shape, generator=generator, dtype=torch.float32)


def generate_synthetic_multimodal_item_features(
    *,
    item_ids: Sequence[int] | Tensor,
    category_ids: Sequence[int] | Tensor,
    brand_ids: Sequence[int] | Tensor,
    price_bucket_ids: Sequence[int] | Tensor,
    latent_dim: int = 16,
    modality_dim: int = 16,
    noise_std: float = 0.05,
    item_noise_std: float = 0.05,
    seed: int = 0,
    normalize: bool = True,
) -> MultimodalItemFeatureBatch:
    """Generate synthetic text/image/metadata item features.

    Args:
        item_ids: item identifiers, usually 1..num_items. 0 may be PAD elsewhere,
            but this function expects actual items.
        category_ids: item category IDs.
        brand_ids: item brand IDs.
        price_bucket_ids: item price bucket IDs.
        latent_dim: hidden semantic dimension used only inside this generator.
        modality_dim: output dimension for each modality.
        noise_std: observation noise added to text/image/metadata vectors.
        item_noise_std: item-specific latent noise. Set to 0 in tests when you
            want identical metadata to produce identical features.
        seed: deterministic seed.
        normalize: if True, L2-normalize each modality and fused vector.

    Returns:
        MultimodalItemFeatureBatch.

    Leakage warning:
        Do not add labels/user preferences/clicks here. The point is to create
        item-side semantic features only.
    """

    if latent_dim <= 0:
        raise ValueError("latent_dim must be positive")
    if modality_dim <= 0:
        raise ValueError("modality_dim must be positive")
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")
    if item_noise_std < 0:
        raise ValueError("item_noise_std must be non-negative")

    item_ids_t = _as_1d_long_tensor(item_ids, name="item_ids")
    category_ids_t = _as_1d_long_tensor(category_ids, name="category_ids")
    brand_ids_t = _as_1d_long_tensor(brand_ids, name="brand_ids")
    price_bucket_ids_t = _as_1d_long_tensor(price_bucket_ids, name="price_bucket_ids")

    n = item_ids_t.numel()
    if not (
        category_ids_t.numel() == n
        and brand_ids_t.numel() == n
        and price_bucket_ids_t.numel() == n
    ):
        raise ValueError("item_ids/category_ids/brand_ids/price_bucket_ids length mismatch")

    generator = torch.Generator().manual_seed(seed)

    num_categories = int(category_ids_t.max().item()) + 1
    num_brands = int(brand_ids_t.max().item()) + 1
    num_price_buckets = int(price_bucket_ids_t.max().item()) + 1

    category_table = _randn(generator, num_categories, latent_dim)
    brand_table = _randn(generator, num_brands, latent_dim)
    price_table = _randn(generator, num_price_buckets, latent_dim)

    # True latent item semantics. This is not returned directly.
    latent = (
        category_table[category_ids_t]
        + 0.7 * brand_table[brand_ids_t]
        + 0.4 * price_table[price_bucket_ids_t]
    )

    if item_noise_std > 0:
        latent = latent + item_noise_std * _randn(generator, n, latent_dim)

    text_projection = _randn(generator, latent_dim, modality_dim) / latent_dim**0.5
    image_projection = _randn(generator, latent_dim, modality_dim) / latent_dim**0.5
    metadata_projection = _randn(generator, latent_dim, modality_dim) / latent_dim**0.5

    text = latent @ text_projection
    image = latent @ image_projection
    metadata = latent @ metadata_projection

    if noise_std > 0:
        text = text + noise_std * _randn(generator, n, modality_dim)
        image = image + noise_std * _randn(generator, n, modality_dim)
        metadata = metadata + noise_std * _randn(generator, n, modality_dim)

    if normalize:
        text = l2_normalize(text)
        image = l2_normalize(image)
        metadata = l2_normalize(metadata)

    fused = (text + image + metadata) / 3.0
    if normalize:
        fused = l2_normalize(fused)

    return MultimodalItemFeatureBatch(
        item_ids=item_ids_t,
        text=text,
        image=image,
        metadata=metadata,
        fused=fused,
    )