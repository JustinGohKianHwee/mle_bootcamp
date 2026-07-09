"""Training smoke test for Day 14 UserMemoryRanker.

This test does not prove the model is good.

It proves something narrower but important:
- dataset examples can be batched
- model forward works
- BCEWithLogitsLoss works
- gradients flow
- optimizer can reduce loss on a tiny fixed batch

If this fails, the Day 14 model is not trainable end-to-end yet.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate
from bootcamp.data.user_memory_dataset import UserMemoryExample, UserMemorySequenceDataset
from bootcamp.models.user_memory_ranker import UserMemoryRanker


BATCH_KEYS = [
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


def stack_examples(examples: list[UserMemoryExample]) -> dict[str, torch.Tensor]:
    batch = {
        key: torch.stack([getattr(example, key) for example in examples], dim=0)
        for key in BATCH_KEYS
    }

    batch["label"] = torch.stack([example.label for example in examples], dim=0)
    return batch


def call_model(
    model: UserMemoryRanker,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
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


def make_dataset() -> UserMemorySequenceDataset:
    data = generate(
        EcommerceConfig(
            n_users=16,
            n_items=80,
            n_categories=8,
            n_brands=12,
            n_price_buckets=5,
            avg_events_per_user=12,
            seed=123,
        )
    )

    return UserMemorySequenceDataset(
        data=data,
        recent_window=4,
        memory_window=6,
        min_candidate_index=2,
    )


def make_model() -> UserMemoryRanker:
    return UserMemoryRanker(
        num_items=80,
        num_actions=4,
        num_categories=8,
        num_brands=12,
        num_price_buckets=5,
        dim=32,
        hidden_dim=64,
        dropout=0.0,
    )


def select_small_training_batch(
    dataset: UserMemorySequenceDataset,
    batch_size: int = 32,
) -> list[UserMemoryExample]:
    """Pick a small batch with at least one positive and one negative label.

    A tiny overfitting smoke test is more meaningful if both classes appear.
    """
    positives: list[UserMemoryExample] = []
    negatives: list[UserMemoryExample] = []

    for idx in range(len(dataset)):
        example = dataset[idx]

        if example.label.item() == 1.0:
            positives.append(example)
        else:
            negatives.append(example)

        if positives and negatives and len(positives) + len(negatives) >= batch_size:
            break

    if not positives or not negatives:
        pytest.skip("synthetic batch did not contain both positive and negative labels")

    examples = positives + negatives
    return examples[:batch_size]


def test_user_memory_ranker_can_overfit_tiny_batch() -> None:
    torch.manual_seed(0)

    dataset = make_dataset()
    examples = select_small_training_batch(dataset, batch_size=32)
    batch = stack_examples(examples)

    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)

    model.train()

    with torch.no_grad():
        initial_logits = call_model(model, batch)
        initial_loss = F.binary_cross_entropy_with_logits(
            initial_logits,
            batch["label"],
        )

    for _ in range(80):
        optimizer.zero_grad()

        logits = call_model(model, batch)
        loss = F.binary_cross_entropy_with_logits(logits, batch["label"])

        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_logits = call_model(model, batch)
        final_loss = F.binary_cross_entropy_with_logits(
            final_logits,
            batch["label"],
        )

    assert torch.isfinite(initial_loss)
    assert torch.isfinite(final_loss)
    assert final_loss.item() < initial_loss.item()


def test_user_memory_ranker_training_updates_parameters() -> None:
    torch.manual_seed(0)

    dataset = make_dataset()
    examples = select_small_training_batch(dataset, batch_size=16)
    batch = stack_examples(examples)

    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)

    before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    logits = call_model(model, batch)
    loss = F.binary_cross_entropy_with_logits(logits, batch["label"])

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    changed = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        changed.append(not torch.allclose(before[name], param.detach()))

    assert any(changed)