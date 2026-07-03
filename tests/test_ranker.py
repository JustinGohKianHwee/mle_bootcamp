import torch
import torch.nn.functional as F
import pytest

from bootcamp.models.ranker import RankerMLP


def make_ranker() -> RankerMLP:
    return RankerMLP(
        num_users=10,
        num_items=20,
        num_categories=5,
        num_brands=6,
        num_price_buckets=4,
        embedding_dim=8,
        hidden_dim=16,
        dropout=0.0,
    )


def test_ranker_forward_shape():
    model = make_ranker()

    user_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    item_ids = torch.tensor([4, 5, 6], dtype=torch.long)
    category_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    brand_ids = torch.tensor([2, 3, 4], dtype=torch.long)
    price_bucket_ids = torch.tensor([0, 1, 2], dtype=torch.long)

    logits = model(
        user_ids,
        item_ids,
        category_ids,
        brand_ids,
        price_bucket_ids,
    )

    assert logits.shape == (3,)


def test_ranker_bce_loss_is_finite():
    model = make_ranker()

    user_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    item_ids = torch.tensor([4, 5, 6, 7], dtype=torch.long)
    category_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    brand_ids = torch.tensor([2, 3, 4, 5], dtype=torch.long)
    price_bucket_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])

    logits = model(
        user_ids,
        item_ids,
        category_ids,
        brand_ids,
        price_bucket_ids,
    )

    loss = F.binary_cross_entropy_with_logits(logits, labels)

    assert torch.isfinite(loss)


def test_ranker_rejects_mismatched_shapes():
    model = make_ranker()

    user_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    item_ids = torch.tensor([4, 5], dtype=torch.long)
    category_ids = torch.tensor([1, 2, 3], dtype=torch.long)
    brand_ids = torch.tensor([2, 3, 4], dtype=torch.long)
    price_bucket_ids = torch.tensor([0, 1, 2], dtype=torch.long)

    with pytest.raises(ValueError):
        model(
            user_ids,
            item_ids,
            category_ids,
            brand_ids,
            price_bucket_ids,
        )


def test_ranker_rejects_out_of_range_ids():
    model = make_ranker()

    user_ids = torch.tensor([1, 10], dtype=torch.long)  # 10 invalid for num_users=10
    item_ids = torch.tensor([4, 5], dtype=torch.long)
    category_ids = torch.tensor([1, 2], dtype=torch.long)
    brand_ids = torch.tensor([2, 3], dtype=torch.long)
    price_bucket_ids = torch.tensor([0, 1], dtype=torch.long)

    with pytest.raises(ValueError):
        model(
            user_ids,
            item_ids,
            category_ids,
            brand_ids,
            price_bucket_ids,
        )


def test_one_optimizer_step_changes_parameters():
    model = make_ranker()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    user_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    item_ids = torch.tensor([4, 5, 6, 7], dtype=torch.long)
    category_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    brand_ids = torch.tensor([2, 3, 4, 5], dtype=torch.long)
    price_bucket_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])

    before = model.user_embedding.weight.detach().clone()

    logits = model(
        user_ids,
        item_ids,
        category_ids,
        brand_ids,
        price_bucket_ids,
    )
    loss = F.binary_cross_entropy_with_logits(logits, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    after = model.user_embedding.weight.detach()

    assert not torch.allclose(before, after)