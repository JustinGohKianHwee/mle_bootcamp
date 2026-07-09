"""Tests for Day 14 memory-augmented ranker."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader

from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate
from bootcamp.data.user_memory_dataset import UserMemorySequenceDataset
from bootcamp.models.user_memory_ranker import UserMemoryRanker


def make_model(dropout: float = 0.0) -> UserMemoryRanker:
    return UserMemoryRanker(
        num_items=50,
        num_actions=4,
        num_categories=8,
        num_brands=10,
        num_price_buckets=5,
        dim=16,
        hidden_dim=32,
        dropout=dropout,
    )


def make_batch(
    batch_size: int = 4,
    recent_len: int = 3,
    memory_len: int = 5,
) -> dict[str, torch.Tensor]:
    return {
        "recent_item_ids": torch.randint(1, 51, (batch_size, recent_len), dtype=torch.long),
        "recent_action_ids": torch.randint(1, 5, (batch_size, recent_len), dtype=torch.long),
        "recent_category_ids": torch.randint(1, 9, (batch_size, recent_len), dtype=torch.long),
        "recent_brand_ids": torch.randint(1, 11, (batch_size, recent_len), dtype=torch.long),
        "recent_price_ids": torch.randint(1, 6, (batch_size, recent_len), dtype=torch.long),
        "recent_mask": torch.ones(batch_size, recent_len, dtype=torch.bool),
        "memory_item_ids": torch.randint(1, 51, (batch_size, memory_len), dtype=torch.long),
        "memory_action_ids": torch.randint(1, 5, (batch_size, memory_len), dtype=torch.long),
        "memory_category_ids": torch.randint(1, 9, (batch_size, memory_len), dtype=torch.long),
        "memory_brand_ids": torch.randint(1, 11, (batch_size, memory_len), dtype=torch.long),
        "memory_price_ids": torch.randint(1, 6, (batch_size, memory_len), dtype=torch.long),
        "memory_mask": torch.ones(batch_size, memory_len, dtype=torch.bool),
        "candidate_item_id": torch.randint(1, 51, (batch_size,), dtype=torch.long),
        "candidate_category_id": torch.randint(1, 9, (batch_size,), dtype=torch.long),
        "candidate_brand_id": torch.randint(1, 11, (batch_size,), dtype=torch.long),
        "candidate_price_id": torch.randint(1, 6, (batch_size,), dtype=torch.long),
    }


def call_model(model: UserMemoryRanker, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return model(
        recent_item_ids=batch["recent_item_ids"],
        recent_action_ids=batch["recent_action_ids"],
        recent_category_ids=batch["recent_category_ids"],
        recent_brand_ids=batch["recent_brand_ids"],
        recent_price_ids=batch["recent_price_ids"],
        recent_mask=batch["recent_mask"],
        memory_item_ids=batch["memory_item_ids"],
        memory_action_ids=batch["memory_action_ids"],
        memory_category_ids=batch["memory_category_ids"],
        memory_brand_ids=batch["memory_brand_ids"],
        memory_price_ids=batch["memory_price_ids"],
        memory_mask=batch["memory_mask"],
        candidate_item_id=batch["candidate_item_id"],
        candidate_category_id=batch["candidate_category_id"],
        candidate_brand_id=batch["candidate_brand_id"],
        candidate_price_id=batch["candidate_price_id"],
    )


def test_forward_output_shape_and_finite() -> None:
    torch.manual_seed(0)
    model = make_model()
    batch = make_batch(batch_size=4)

    logits = call_model(model, batch)

    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()


def test_forward_handles_empty_memory_without_nans() -> None:
    torch.manual_seed(0)
    model = make_model()
    batch = make_batch(batch_size=3)

    batch["memory_mask"] = torch.zeros_like(batch["memory_mask"])
    batch["memory_item_ids"] = torch.zeros_like(batch["memory_item_ids"])
    batch["memory_action_ids"] = torch.zeros_like(batch["memory_action_ids"])
    batch["memory_category_ids"] = torch.zeros_like(batch["memory_category_ids"])
    batch["memory_brand_ids"] = torch.zeros_like(batch["memory_brand_ids"])
    batch["memory_price_ids"] = torch.zeros_like(batch["memory_price_ids"])

    logits = call_model(model, batch)

    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()


def test_forward_handles_empty_recent_history_without_nans() -> None:
    torch.manual_seed(0)
    model = make_model()
    batch = make_batch(batch_size=3)

    batch["recent_mask"] = torch.zeros_like(batch["recent_mask"])
    batch["recent_item_ids"] = torch.zeros_like(batch["recent_item_ids"])
    batch["recent_action_ids"] = torch.zeros_like(batch["recent_action_ids"])
    batch["recent_category_ids"] = torch.zeros_like(batch["recent_category_ids"])
    batch["recent_brand_ids"] = torch.zeros_like(batch["recent_brand_ids"])
    batch["recent_price_ids"] = torch.zeros_like(batch["recent_price_ids"])

    logits = call_model(model, batch)

    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()


def test_masked_recent_pad_content_does_not_affect_output() -> None:
    torch.manual_seed(0)
    model = make_model()
    model.eval()

    batch = make_batch(batch_size=2, recent_len=4, memory_len=5)

    # Last two recent positions are masked out.
    batch["recent_mask"][:, 2:] = False

    batch_a = {key: value.clone() for key, value in batch.items()}
    batch_b = {key: value.clone() for key, value in batch.items()}

    # Change only masked/PAD recent content.
    batch_b["recent_item_ids"][:, 2:] = 49
    batch_b["recent_action_ids"][:, 2:] = 4
    batch_b["recent_category_ids"][:, 2:] = 8
    batch_b["recent_brand_ids"][:, 2:] = 10
    batch_b["recent_price_ids"][:, 2:] = 5

    logits_a = call_model(model, batch_a)
    logits_b = call_model(model, batch_b)

    assert torch.allclose(logits_a, logits_b, atol=1e-6)


def test_masked_memory_pad_content_does_not_affect_output() -> None:
    torch.manual_seed(0)
    model = make_model()
    model.eval()

    batch = make_batch(batch_size=2, recent_len=4, memory_len=5)

    # Last three memory positions are masked out.
    batch["memory_mask"][:, 2:] = False

    batch_a = {key: value.clone() for key, value in batch.items()}
    batch_b = {key: value.clone() for key, value in batch.items()}

    # Change only masked/PAD memory content.
    batch_b["memory_item_ids"][:, 2:] = 49
    batch_b["memory_action_ids"][:, 2:] = 4
    batch_b["memory_category_ids"][:, 2:] = 8
    batch_b["memory_brand_ids"][:, 2:] = 10
    batch_b["memory_price_ids"][:, 2:] = 5

    logits_a = call_model(model, batch_a)
    logits_b = call_model(model, batch_b)

    assert torch.allclose(logits_a, logits_b, atol=1e-6)


def test_gradients_flow_through_model() -> None:
    torch.manual_seed(0)
    model = make_model()
    batch = make_batch(batch_size=4)

    logits = call_model(model, batch)
    loss = logits.mean()
    loss.backward()

    grads = [
        param.grad
        for param in model.parameters()
        if param.requires_grad and param.grad is not None
    ]

    assert grads
    assert any(torch.any(grad != 0) for grad in grads)


def stack_examples(examples: list[object]) -> dict[str, torch.Tensor]:
    keys = [
        "recent_item_ids",
        "recent_action_ids",
        "recent_category_ids",
        "recent_brand_ids",
        "recent_price_ids",
        "recent_mask",
        "memory_item_ids",
        "memory_action_ids",
        "memory_category_ids",
        "memory_brand_ids",
        "memory_price_ids",
        "memory_mask",
        "candidate_item_id",
        "candidate_category_id",
        "candidate_brand_id",
        "candidate_price_id",
    ]

    return {
        key: torch.stack([getattr(example, key) for example in examples], dim=0)
        for key in keys
    }


def test_model_accepts_batch_from_user_memory_dataset() -> None:
    data = generate(
        EcommerceConfig(
            n_users=4,
            n_items=50,
            n_categories=8,
            n_brands=10,
            n_price_buckets=5,
            avg_events_per_user=8,
            seed=123,
        )
    )

    dataset = UserMemorySequenceDataset(
        data=data,
        recent_window=3,
        memory_window=4,
    )

    examples = [dataset[i] for i in range(4)]
    batch = stack_examples(examples)

    model = make_model()

    logits = call_model(model, batch)

    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()


def test_constructor_rejects_invalid_dims() -> None:
    with pytest.raises(ValueError, match="num_items must be positive"):
        UserMemoryRanker(
            num_items=0,
            num_actions=4,
            num_categories=8,
            num_brands=10,
            num_price_buckets=5,
            dim=16,
            hidden_dim=32,
        )

    with pytest.raises(ValueError, match="dim must be positive"):
        UserMemoryRanker(
            num_items=50,
            num_actions=4,
            num_categories=8,
            num_brands=10,
            num_price_buckets=5,
            dim=0,
            hidden_dim=32,
        )


def test_forward_rejects_wrong_recent_shape() -> None:
    model = make_model()
    batch = make_batch()

    batch["recent_item_ids"] = torch.randint(1, 51, (4, 3, 1), dtype=torch.long)

    with pytest.raises(ValueError, match="recent_item_ids must have shape"):
        call_model(model, batch)


def test_forward_rejects_non_bool_mask() -> None:
    model = make_model()
    batch = make_batch()

    batch["memory_mask"] = torch.ones_like(batch["memory_item_ids"], dtype=torch.long)

    with pytest.raises(ValueError, match="memory_mask must have dtype torch.bool"):
        call_model(model, batch)


def test_forward_rejects_candidate_zero_id() -> None:
    model = make_model()
    batch = make_batch()

    batch["candidate_item_id"][0] = 0

    with pytest.raises(ValueError, match="candidate_item_id ids must be in"):
        call_model(model, batch)


def test_forward_rejects_out_of_range_id() -> None:
    model = make_model()
    batch = make_batch()

    batch["recent_item_ids"][0, 0] = 999

    with pytest.raises(ValueError, match="recent_item_ids ids must be in"):
        call_model(model, batch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_user_memory_ranker_cuda_forward() -> None:
    torch.manual_seed(0)
    model = make_model().cuda()
    batch = make_batch(batch_size=4)

    batch = {key: value.cuda() for key, value in batch.items()}

    logits = call_model(model, batch)

    assert logits.device.type == "cuda"
    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()