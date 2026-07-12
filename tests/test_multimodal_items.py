import pytest
import torch

from bootcamp.features.multimodal_items import (
    MultimodalItemFeatureBatch,
    generate_synthetic_multimodal_item_features,
    l2_normalize,
)


def test_l2_normalize_produces_unit_vectors() -> None:
    x = torch.tensor([[3.0, 4.0], [1.0, 0.0]])
    y = l2_normalize(x)

    assert y.shape == x.shape
    assert torch.allclose(y.norm(dim=-1), torch.ones(2), atol=1e-6)


def test_multimodal_feature_batch_validates_shapes() -> None:
    item_ids = torch.tensor([1, 2, 3])
    text = torch.randn(3, 4)
    image = torch.randn(3, 4)
    metadata = torch.randn(3, 4)
    fused = torch.randn(3, 4)

    batch = MultimodalItemFeatureBatch(
        item_ids=item_ids,
        text=text,
        image=image,
        metadata=metadata,
        fused=fused,
    )

    assert batch.item_ids.shape == (3,)
    assert batch.text.shape == (3, 4)


def test_multimodal_feature_batch_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="first dimension"):
        MultimodalItemFeatureBatch(
            item_ids=torch.tensor([1, 2, 3]),
            text=torch.randn(2, 4),
            image=torch.randn(3, 4),
            metadata=torch.randn(3, 4),
            fused=torch.randn(3, 4),
        )


def test_generate_synthetic_multimodal_features_shapes_and_determinism() -> None:
    kwargs = dict(
        item_ids=[1, 2, 3, 4],
        category_ids=[0, 0, 1, 1],
        brand_ids=[0, 1, 0, 1],
        price_bucket_ids=[0, 1, 0, 1],
        latent_dim=8,
        modality_dim=6,
        seed=123,
    )

    a = generate_synthetic_multimodal_item_features(**kwargs)
    b = generate_synthetic_multimodal_item_features(**kwargs)

    assert a.item_ids.tolist() == [1, 2, 3, 4]
    assert a.text.shape == (4, 6)
    assert a.image.shape == (4, 6)
    assert a.metadata.shape == (4, 6)
    assert a.fused.shape == (4, 6)

    assert torch.allclose(a.text, b.text)
    assert torch.allclose(a.image, b.image)
    assert torch.allclose(a.metadata, b.metadata)
    assert torch.allclose(a.fused, b.fused)


def test_generate_synthetic_multimodal_features_normalized_by_default() -> None:
    features = generate_synthetic_multimodal_item_features(
        item_ids=[1, 2, 3],
        category_ids=[0, 1, 2],
        brand_ids=[0, 1, 2],
        price_bucket_ids=[0, 1, 2],
        latent_dim=8,
        modality_dim=6,
        seed=123,
    )

    assert torch.allclose(features.text.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(features.image.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(features.metadata.norm(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(features.fused.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_related_metadata_items_have_higher_similarity_than_unrelated_items() -> None:
    features = generate_synthetic_multimodal_item_features(
        item_ids=[1, 2, 3],
        category_ids=[0, 0, 5],
        brand_ids=[0, 0, 5],
        price_bucket_ids=[0, 0, 5],
        latent_dim=8,
        modality_dim=8,
        noise_std=0.0,
        item_noise_std=0.0,
        seed=123,
    )

    similarity = features.fused @ features.fused.T

    sim_1_2 = float(similarity[0, 1].item())
    sim_1_3 = float(similarity[0, 2].item())

    assert sim_1_2 > sim_1_3


def test_generator_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        generate_synthetic_multimodal_item_features(
            item_ids=[1, 2, 3],
            category_ids=[0, 1],
            brand_ids=[0, 1, 2],
            price_bucket_ids=[0, 1, 2],
        )


def test_generator_rejects_negative_ids() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        generate_synthetic_multimodal_item_features(
            item_ids=[1, 2, 3],
            category_ids=[0, -1, 2],
            brand_ids=[0, 1, 2],
            price_bucket_ids=[0, 1, 2],
        )