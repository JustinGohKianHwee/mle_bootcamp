from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from bootcamp.data.long_history_dataset import CompressedLongHistorySequenceDataset
from bootcamp.models.bst import RichHistoryRanker


@dataclass(frozen=True)
class DummyItem:
    item_id: int
    category_id: int
    brand_id: int
    price_bucket_id: int


@dataclass(frozen=True)
class DummyInteraction:
    user_id: int
    item_id: int
    action: str
    timestamp: int


def make_item(
    item_id: int,
    category_id: int = 1,
    brand_id: int = 1,
    price_bucket_id: int = 1,
) -> DummyItem:
    return DummyItem(
        item_id=item_id,
        category_id=category_id,
        brand_id=brand_id,
        price_bucket_id=price_bucket_id,
    )


def make_event(
    user_id: int,
    item_id: int,
    action: str,
    timestamp: int,
) -> DummyInteraction:
    return DummyInteraction(
        user_id=user_id,
        item_id=item_id,
        action=action,
        timestamp=timestamp,
    )


def make_items_by_id(n: int = 12) -> dict[int, DummyItem]:
    return {
        item_id: make_item(
            item_id=item_id,
            category_id=((item_id - 1) % 3) + 1,
            brand_id=((item_id - 1) % 4) + 1,
            price_bucket_id=((item_id - 1) % 2) + 1,
        )
        for item_id in range(1, n + 1)
    }


def make_tiny_interactions() -> list[DummyInteraction]:
    """Create a tiny deterministic dataset for compressed-history training.

    This is intentionally simple:
    - even candidate items tend to be positive
    - odd candidate items tend to be negative
    - users have enough history for summary tokens to appear
    """
    interactions: list[DummyInteraction] = []

    # Eight users, each with eight events.
    # First event creates history. Later events become candidate examples.
    pattern = [
        (1, "impression"),
        (2, "click"),
        (3, "impression"),
        (4, "purchase"),
        (5, "impression"),
        (6, "add_to_cart"),
        (7, "impression"),
        (8, "click"),
    ]

    for user_id in range(1, 9):
        for timestamp, (item_id, action) in enumerate(pattern, start=1):
            interactions.append(
                make_event(
                    user_id=user_id,
                    item_id=item_id,
                    action=action,
                    timestamp=timestamp,
                )
            )

    return interactions


def make_dataset(recent_len: int = 3) -> CompressedLongHistorySequenceDataset:
    return CompressedLongHistorySequenceDataset(
        interactions=make_tiny_interactions(),
        items_by_id=make_items_by_id(n=12),
        recent_len=recent_len,
        min_history_len=1,
    )


def make_model(dataset: CompressedLongHistorySequenceDataset) -> RichHistoryRanker:
    return RichHistoryRanker(
        num_items=dataset.num_items_for_model,
        num_actions=dataset.num_actions_for_model,
        num_categories=3,
        num_brands=4,
        num_price_buckets=2,
        d_model=8,
        max_seq_len=dataset.max_seq_len,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
    )


def forward_from_batch(
    model: RichHistoryRanker,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    return model(
        item_ids=batch["item_ids"],
        action_ids=batch["action_ids"],
        category_ids=batch["category_ids"],
        brand_ids=batch["brand_ids"],
        price_bucket_ids=batch["price_bucket_ids"],
        attention_mask=batch["attention_mask"],
        candidate_item_id=batch["candidate_item_id"],
    )


def train_one_step(
    model: RichHistoryRanker,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
) -> torch.Tensor:
    model.train()

    optimizer.zero_grad(set_to_none=True)

    logits = forward_from_batch(model, batch)
    labels = batch["label"]

    assert logits.shape == labels.shape

    loss = loss_fn(logits, labels)
    assert torch.isfinite(loss).item()

    loss.backward()
    optimizer.step()

    return loss.detach()


@torch.no_grad()
def mean_loss(
    model: RichHistoryRanker,
    loader: DataLoader,
    loss_fn: nn.Module,
) -> float:
    model.eval()

    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        logits = forward_from_batch(model, batch)
        labels = batch["label"]

        assert logits.shape == labels.shape

        loss = loss_fn(logits, labels)
        assert torch.isfinite(loss).item()

        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

    return total_loss / total_examples


def test_compressed_training_step_runs_and_loss_is_finite() -> None:
    torch.manual_seed(0)

    dataset = make_dataset(recent_len=3)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    model = make_model(dataset)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    batch = next(iter(loader))
    loss = train_one_step(model, batch, optimizer, loss_fn)

    assert loss.ndim == 0
    assert torch.isfinite(loss).item()


def test_compressed_training_updates_parameters() -> None:
    torch.manual_seed(0)

    dataset = make_dataset(recent_len=3)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    model = make_model(dataset)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    batch = next(iter(loader))

    before = [
        param.detach().clone()
        for param in model.parameters()
        if param.requires_grad
    ]

    _ = train_one_step(model, batch, optimizer, loss_fn)

    after = [
        param.detach().clone()
        for param in model.parameters()
        if param.requires_grad
    ]

    changed = any(
        not torch.equal(before_param, after_param)
        for before_param, after_param in zip(before, after)
    )

    assert changed


def test_compressed_loss_decreases_on_tiny_dataset() -> None:
    torch.manual_seed(0)

    dataset = make_dataset(recent_len=3)

    train_generator = torch.Generator().manual_seed(0)
    train_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        generator=train_generator,
    )
    eval_loader = DataLoader(dataset, batch_size=8, shuffle=False)

    model = make_model(dataset)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)

    initial_loss = mean_loss(model, eval_loader, loss_fn)

    for _ in range(30):
        for batch in train_loader:
            _ = train_one_step(model, batch, optimizer, loss_fn)

    final_loss = mean_loss(model, eval_loader, loss_fn)

    assert final_loss < initial_loss, (
        f"Loss did not decrease. Initial={initial_loss:.4f}, "
        f"Final={final_loss:.4f}"
    )


def test_compressed_batches_include_summary_token_when_history_is_old_enough() -> None:
    dataset = make_dataset(recent_len=3)
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    batch = next(iter(loader))

    has_summary_token = torch.any(batch["item_ids"] == dataset.summary_item_id).item()
    has_summary_action = torch.any(batch["action_ids"] == dataset.summary_action_id).item()

    assert has_summary_token
    assert has_summary_action


def test_model_uses_summary_aware_id_ranges() -> None:
    dataset = make_dataset(recent_len=3)
    model = make_model(dataset)

    assert model.num_items == dataset.num_items_for_model
    assert model.num_actions == dataset.num_actions_for_model
    assert model.max_seq_len == dataset.max_seq_len