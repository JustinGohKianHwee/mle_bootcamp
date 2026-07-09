from __future__ import annotations

import pytest
import torch
from torch import nn

from bootcamp.models.bst import RichHistoryRanker


def make_model(
    *,
    num_items: int = 20,
    num_actions: int = 4,
    num_categories: int = 5,
    num_brands: int = 6,
    num_price_buckets: int = 3,
    d_model: int = 8,
    max_seq_len: int = 5,
    num_layers: int = 1,
    num_heads: int = 2,
    dropout: float = 0.0,
) -> RichHistoryRanker:
    return RichHistoryRanker(
        num_items=num_items,
        num_actions=num_actions,
        num_categories=num_categories,
        num_brands=num_brands,
        num_price_buckets=num_price_buckets,
        d_model=d_model,
        max_seq_len=max_seq_len,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
    )


def make_batch(batch_size: int = 3, seq_len: int = 5) -> dict[str, torch.Tensor]:
    item_ids = torch.tensor(
        [
            [0, 0, 1, 2, 3],
            [0, 4, 5, 6, 7],
            [8, 9, 10, 11, 12],
        ],
        dtype=torch.long,
    )[:batch_size, :seq_len]

    action_ids = torch.where(item_ids == 0, torch.zeros_like(item_ids), torch.ones_like(item_ids))
    category_ids = torch.where(item_ids == 0, torch.zeros_like(item_ids), (item_ids % 5) + 1)
    brand_ids = torch.where(item_ids == 0, torch.zeros_like(item_ids), (item_ids % 6) + 1)
    price_bucket_ids = torch.where(item_ids == 0, torch.zeros_like(item_ids), (item_ids % 3) + 1)
    attention_mask = (item_ids != 0).long()

    return {
        "item_ids": item_ids,
        "action_ids": action_ids,
        "category_ids": category_ids,
        "brand_ids": brand_ids,
        "price_bucket_ids": price_bucket_ids,
        "attention_mask": attention_mask,
        "candidate_item_id": torch.tensor([1, 2, 3], dtype=torch.long)[:batch_size],
    }


def test_forward_returns_shape_B() -> None:
    model = make_model()
    batch = make_batch()

    logits = model(**batch)

    assert logits.shape == (3,)


def test_encode_history_returns_shape_B_T_D() -> None:
    model = make_model()
    batch = make_batch()

    token_states = model.encode_history(
        item_ids=batch["item_ids"],
        action_ids=batch["action_ids"],
        category_ids=batch["category_ids"],
        brand_ids=batch["brand_ids"],
        price_bucket_ids=batch["price_bucket_ids"],
        attention_mask=batch["attention_mask"]
    )

    assert token_states.shape == (3, 5, model.d_model)


def test_feature_fusion_shape_and_sum_before_transformer() -> None:
    model = make_model(d_model=4, max_seq_len=3)

    # Isolate feature fusion by removing transformer/norm effects.
    model.blocks = nn.ModuleList([])
    model.final_norm = nn.Identity()

    with torch.no_grad():
        for emb in [
            model.item_embedding,
            model.action_embedding,
            model.category_embedding,
            model.brand_embedding,
            model.price_embedding,
            model.position_embedding,
        ]:
            emb.weight.zero_()

        model.item_embedding.weight[1].fill_(1.0)
        model.action_embedding.weight[1].fill_(2.0)
        model.category_embedding.weight[1].fill_(3.0)
        model.brand_embedding.weight[1].fill_(4.0)
        model.price_embedding.weight[1].fill_(5.0)
        model.position_embedding.weight[0].fill_(6.0)

    token_states = model.encode_history(
        item_ids=torch.tensor([[1, 0, 0]], dtype=torch.long),
        action_ids=torch.tensor([[1, 0, 0]], dtype=torch.long),
        category_ids=torch.tensor([[1, 0, 0]], dtype=torch.long),
        brand_ids=torch.tensor([[1, 0, 0]], dtype=torch.long),
        price_bucket_ids=torch.tensor([[1, 0, 0]], dtype=torch.long),
        attention_mask=torch.tensor([[1, 0, 0]], dtype=torch.long),
    )

    # First token = 1 + 2 + 3 + 4 + 5 + 6 = 21 in every dim.
    assert torch.allclose(token_states[0, 0], torch.full((4,), 21.0))


def test_masked_mean_pooling_ignores_padding() -> None:
    model = make_model(d_model=4)

    token_states = torch.tensor(
        [
            [
                [100.0, 100.0, 100.0, 100.0],  # PAD, should be ignored
                [2.0, 4.0, 6.0, 8.0],
                [4.0, 6.0, 8.0, 10.0],
            ]
        ]
    )
    attention_mask = torch.tensor([[0, 1, 1]], dtype=torch.long)

    pooled = model.masked_mean_pool(token_states, attention_mask)

    expected = torch.tensor([[3.0, 5.0, 7.0, 9.0]])
    assert torch.allclose(pooled, expected)


def test_all_pad_history_does_not_nan() -> None:
    model = make_model(d_model=4)

    token_states = torch.randn(2, 5, 4)
    attention_mask = torch.zeros(2, 5, dtype=torch.long)

    pooled = model.masked_mean_pool(token_states, attention_mask)

    assert pooled.shape == (2, 4)
    assert torch.isfinite(pooled).all()
    assert torch.allclose(pooled, torch.zeros_like(pooled))


def test_candidate_item_affects_logit() -> None:
    model = make_model(d_model=4, max_seq_len=3)

    # Make candidate effect deterministic.
    model.scorer = nn.Linear(3 * model.d_model, 1, bias=False)

    with torch.no_grad():
        model.scorer.weight.zero_()
        # Use only candidate-vector slice of concat([history, candidate, history*candidate]).
        model.scorer.weight[:, model.d_model : 2 * model.d_model] = 1.0

        model.item_embedding.weight.zero_()
        model.item_embedding.weight[1].fill_(1.0)
        model.item_embedding.weight[2].fill_(2.0)

    common = {
        "item_ids": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
        "action_ids": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
        "category_ids": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
        "brand_ids": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
        "price_bucket_ids": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.long),
    }

    logits = model(
        **common,
        candidate_item_id=torch.tensor([1, 2], dtype=torch.long),
    )

    assert logits[1] > logits[0]


def test_backward_pass_produces_gradients() -> None:
    model = make_model()
    batch = make_batch()
    labels = torch.tensor([1.0, 0.0, 1.0])

    logits = model(**batch)
    loss = nn.BCEWithLogitsLoss()(logits, labels)
    loss.backward()

    grad_norm = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_norm += float(param.grad.abs().sum().item())

    assert grad_norm > 0.0


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"num_items": 0},
        {"num_actions": 0},
        {"num_categories": 0},
        {"num_brands": 0},
        {"num_price_buckets": 0},
        {"d_model": 0},
        {"max_seq_len": 0},
        {"num_layers": 0},
        {"num_heads": 0},
    ],
)
def test_init_rejects_non_positive_args(bad_kwargs: dict[str, int]) -> None:
    kwargs = {
        "num_items": 20,
        "num_actions": 4,
        "num_categories": 5,
        "num_brands": 6,
        "num_price_buckets": 3,
        "d_model": 8,
        "max_seq_len": 5,
        "num_layers": 1,
        "num_heads": 2,
    }
    kwargs.update(bad_kwargs)

    with pytest.raises(ValueError):
        RichHistoryRanker(**kwargs)


def test_init_rejects_d_model_not_divisible_by_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        make_model(d_model=7, num_heads=2)


def test_init_rejects_nonzero_pad_id_for_now() -> None:
    with pytest.raises(ValueError, match="pad_id=0"):
        RichHistoryRanker(
            num_items=20,
            num_actions=4,
            num_categories=5,
            num_brands=6,
            num_price_buckets=3,
            d_model=8,
            max_seq_len=5,
            pad_id=99,
        )


def test_forward_rejects_wrong_sequence_shape() -> None:
    model = make_model()
    batch = make_batch()
    batch["item_ids"] = batch["item_ids"].unsqueeze(0)

    with pytest.raises(ValueError, match="item_ids"):
        model(**batch)


def test_forward_rejects_mismatched_sequence_shapes() -> None:
    model = make_model()
    batch = make_batch()
    batch["brand_ids"] = batch["brand_ids"][:, :-1]

    with pytest.raises(ValueError, match="brand_ids"):
        model(**batch)


def test_forward_rejects_sequence_longer_than_max_seq_len() -> None:
    model = make_model(max_seq_len=4)
    batch = make_batch(seq_len=5)

    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model(**batch)


def test_forward_rejects_candidate_shape_not_B() -> None:
    model = make_model()
    batch = make_batch()
    batch["candidate_item_id"] = batch["candidate_item_id"].unsqueeze(-1)

    with pytest.raises(ValueError, match="candidate_item_id"):
        model(**batch)


def test_forward_rejects_float_id_tensors() -> None:
    model = make_model()
    batch = make_batch()
    batch["item_ids"] = batch["item_ids"].float()

    with pytest.raises(ValueError, match="item_ids.*long"):
        model(**batch)


def test_forward_rejects_nonbinary_attention_mask() -> None:
    model = make_model()
    batch = make_batch()
    batch["attention_mask"][0, 0] = 2

    with pytest.raises(ValueError, match="attention_mask"):
        model(**batch)


def test_forward_rejects_item_id_above_range() -> None:
    model = make_model(num_items=20)
    batch = make_batch()
    batch["item_ids"][0, -1] = 21

    with pytest.raises(ValueError, match="item_ids"):
        model(**batch)


def test_forward_rejects_candidate_pad_id() -> None:
    model = make_model()
    batch = make_batch()
    batch["candidate_item_id"][0] = 0

    with pytest.raises(ValueError, match="candidate_item_id"):
        model(**batch)


def test_forward_rejects_candidate_id_above_range() -> None:
    model = make_model(num_items=20)
    batch = make_batch()
    batch["candidate_item_id"][0] = 21

    with pytest.raises(ValueError, match="candidate_item_id"):
        model(**batch)

def test_encode_history_uses_real_token_relative_positions_for_left_padding() -> None:
    model = make_model(d_model=4, max_seq_len=4)

    # Isolate embedding fusion from transformer/norm effects.
    model.blocks = nn.ModuleList([])
    model.final_norm = nn.Identity()

    with torch.no_grad():
        for emb in [
            model.item_embedding,
            model.action_embedding,
            model.category_embedding,
            model.brand_embedding,
            model.price_embedding,
            model.position_embedding,
        ]:
            emb.weight.zero_()

        # Same real token features.
        model.item_embedding.weight[1].fill_(1.0)
        model.action_embedding.weight[1].fill_(2.0)
        model.category_embedding.weight[1].fill_(3.0)
        model.brand_embedding.weight[1].fill_(4.0)
        model.price_embedding.weight[1].fill_(5.0)

        # Make absolute positions visibly different.
        model.position_embedding.weight[0].fill_(10.0)
        model.position_embedding.weight[1].fill_(20.0)
        model.position_embedding.weight[2].fill_(30.0)
        model.position_embedding.weight[3].fill_(40.0)

    short = model.encode_history(
        item_ids=torch.tensor([[1]], dtype=torch.long),
        action_ids=torch.tensor([[1]], dtype=torch.long),
        category_ids=torch.tensor([[1]], dtype=torch.long),
        brand_ids=torch.tensor([[1]], dtype=torch.long),
        price_bucket_ids=torch.tensor([[1]], dtype=torch.long),
        attention_mask=torch.tensor([[1]], dtype=torch.long),
    )

    left_padded = model.encode_history(
        item_ids=torch.tensor([[0, 0, 0, 1]], dtype=torch.long),
        action_ids=torch.tensor([[0, 0, 0, 1]], dtype=torch.long),
        category_ids=torch.tensor([[0, 0, 0, 1]], dtype=torch.long),
        brand_ids=torch.tensor([[0, 0, 0, 1]], dtype=torch.long),
        price_bucket_ids=torch.tensor([[0, 0, 0, 1]], dtype=torch.long),
        attention_mask=torch.tensor([[0, 0, 0, 1]], dtype=torch.long),
    )

    # The same single real event should receive the same relative position.
    assert torch.allclose(short[0, 0], left_padded[0, -1])

def test_encode_history_zeroes_pad_token_states() -> None:
    model = make_model(d_model=4, max_seq_len=4)

    token_states = model.encode_history(
        item_ids=torch.tensor([[0, 0, 1, 2]], dtype=torch.long),
        action_ids=torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
        category_ids=torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
        brand_ids=torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
        price_bucket_ids=torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
        attention_mask=torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
    )

    assert torch.allclose(token_states[0, 0], torch.zeros_like(token_states[0, 0]))
    assert torch.allclose(token_states[0, 1], torch.zeros_like(token_states[0, 1]))


# ---------------------------------------------------------------------------
# Candidate cross-attention pooling (DIN/BST-style).
# ---------------------------------------------------------------------------


def test_invalid_pooling_rejected() -> None:
    with pytest.raises(ValueError):
        make_model_kw(pooling="nonsense")


def make_model_kw(**kwargs) -> RichHistoryRanker:
    defaults = dict(
        num_items=20,
        num_actions=4,
        num_categories=5,
        num_brands=6,
        num_price_buckets=3,
        d_model=8,
        max_seq_len=5,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
    )
    defaults.update(kwargs)
    return RichHistoryRanker(**defaults)


def test_candidate_attention_forward_shape_and_finite_grad() -> None:
    model = make_model_kw(pooling="candidate_attention")
    batch = make_batch()

    logits = model(**batch)
    assert logits.shape == (3,)

    logits.sum().backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_candidate_attention_pool_is_convex_over_real_tokens() -> None:
    model = make_model_kw(pooling="candidate_attention", d_model=4, max_seq_len=4)

    token_states = torch.randn(1, 4, 4)
    attention_mask = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
    candidate_vec = torch.randn(1, 4)

    pooled = model.candidate_attention_pool(
        token_states, attention_mask=attention_mask, candidate_vec=candidate_vec
    )

    # Pooled vector is a convex combination of the two REAL tokens only.
    real = token_states[0, 2:]  # (2, 4)
    lo = real.min(dim=0).values
    hi = real.max(dim=0).values
    assert torch.all(pooled[0] >= lo - 1e-5)
    assert torch.all(pooled[0] <= hi + 1e-5)


def test_candidate_attention_pool_ignores_pad_token_content() -> None:
    # PAD token *content* must not affect the pooled output (PAD is masked out).
    model = make_model_kw(pooling="candidate_attention", d_model=4, max_seq_len=4)

    attention_mask = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
    candidate_vec = torch.randn(1, 4)

    base = torch.randn(1, 4, 4)
    altered = base.clone()
    altered[0, :2] = 999.0  # scribble on PAD positions

    pooled_base = model.candidate_attention_pool(
        base, attention_mask=attention_mask, candidate_vec=candidate_vec
    )
    pooled_altered = model.candidate_attention_pool(
        altered, attention_mask=attention_mask, candidate_vec=candidate_vec
    )

    assert torch.allclose(pooled_base, pooled_altered, atol=1e-5)


def test_candidate_attention_pool_depends_on_candidate() -> None:
    # Different candidates should generally produce different pooled vectors,
    # unlike mean pooling which is candidate-independent.
    model = make_model_kw(pooling="candidate_attention", d_model=4, max_seq_len=4)

    token_states = torch.randn(1, 4, 4)
    attention_mask = torch.tensor([[1, 1, 1, 1]], dtype=torch.long)

    pooled_a = model.candidate_attention_pool(
        token_states, attention_mask=attention_mask, candidate_vec=torch.ones(1, 4)
    )
    pooled_b = model.candidate_attention_pool(
        token_states, attention_mask=attention_mask, candidate_vec=-torch.ones(1, 4)
    )

    assert not torch.allclose(pooled_a, pooled_b, atol=1e-4)