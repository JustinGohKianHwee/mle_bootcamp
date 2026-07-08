from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from bootcamp.data.rich_sequence_dataset import RichBehaviorSequenceDataset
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
            category_id=(item_id % 3) + 1,
            brand_id=(item_id % 4) + 1,
            price_bucket_id=(item_id % 2) + 1,
        )
        for item_id in range(1, n + 1)
    }


def make_tiny_interactions() -> list[DummyInteraction]:
    """Create a tiny deterministic dataset for BST training smoke tests.

    Each user has:
    - one initial history event
    - positive candidate events: click / purchase / add_to_cart
    - negative candidate events: impression

    The dataset is not meant to be realistic. It is only meant to verify:
    dataset -> dataloader -> model -> BCE loss -> optimizer step.
    """
    interactions: list[DummyInteraction] = []

    # Four users, each with 6 events.
    # The first event only creates history; later events become training candidates.
    user_patterns = {
        1: [
            (1, "impression"),
            (2, "click"),
            (3, "purchase"),
            (4, "impression"),
            (2, "click"),
            (5, "impression"),
        ],
        2: [
            (6, "impression"),
            (7, "click"),
            (8, "purchase"),
            (9, "impression"),
            (7, "add_to_cart"),
            (10, "impression"),
        ],
        3: [
            (1, "impression"),
            (3, "click"),
            (5, "purchase"),
            (2, "impression"),
            (3, "add_to_cart"),
            (4, "impression"),
        ],
        4: [
            (6, "impression"),
            (8, "click"),
            (10, "purchase"),
            (7, "impression"),
            (8, "add_to_cart"),
            (9, "impression"),
        ],
    }

    for user_id, events in user_patterns.items():
        for timestamp, (item_id, action) in enumerate(events, start=1):
            interactions.append(
                make_event(
                    user_id=user_id,
                    item_id=item_id,
                    action=action,
                    timestamp=timestamp,
                )
            )

    return interactions


def make_dataset(max_seq_len: int = 4) -> RichBehaviorSequenceDataset:
    return RichBehaviorSequenceDataset(
        interactions=make_tiny_interactions(),
        items_by_id=make_items_by_id(n=12),
        max_seq_len=max_seq_len,
        min_history_len=1,
    )


def make_model(max_seq_len: int = 4) -> RichHistoryRanker:
    return RichHistoryRanker(
        num_items=12,
        num_actions=4,
        num_categories=3,
        num_brands=4,
        num_price_buckets=2,
        d_model=8,
        max_seq_len=max_seq_len,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
    )


def forward_from_batch(
    model: RichHistoryRanker,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Run the model on a DataLoader batch.

    Returns:
        logits: (B,)
    """
    res = model(
        item_ids = batch["item_ids"],
        action_ids = batch["action_ids"],
        category_ids = batch["category_ids"],
        brand_ids = batch["brand_ids"],
        price_bucket_ids = batch["price_bucket_ids"],
        attention_mask = batch["attention_mask"],
        candidate_item_id = batch["candidate_item_id"]
    )

    return res



def train_one_step(
    model: RichHistoryRanker,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
) -> torch.Tensor:
    """One standard supervised training step.

    Returns:
        loss tensor after forward pass.
    """
    model.train()
    optimizer.zero_grad()
    logits = forward_from_batch(model, batch)
    labels = batch["label"]
    assert logits.shape == labels.shape
    loss = loss_fn(logits, labels)
    assert torch.isfinite(loss).item()
    loss.backward()
    optimizer.step()
    return loss.detach()


def test_bst_training_step_runs_and_loss_is_finite() -> None:
    dataset = make_dataset(max_seq_len=4)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    model = make_model(max_seq_len=4)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    batch = next(iter(loader))

    loss = train_one_step(model,batch,optimizer,loss_fn)

    assert loss.ndim == 0, f"Expected scalar loss (0 dimensions), got shape {loss.shape}"

    assert torch.isfinite(loss).item(), f"Loss is not finite! Got: {loss.item()}"


def test_bst_training_updates_parameters() -> None:
    dataset = make_dataset(max_seq_len=4)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    model = make_model(max_seq_len=4)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    batch = next(iter(loader))

    before = [p.detach().clone() for p in model.parameters() if p.requires_grad]

    train_one_step(model, batch, optimizer, loss_fn)

    after = [p.detach().clone() for p in model.parameters() if p.requires_grad]

    any_param_changed = False
    for b, a in zip(before, after):
        if not torch.equal(b, a):
            any_param_changed = True
            break

    assert any_param_changed, "No model parameters were updated during the training step! Check your backward pass and optimizer."


def mean_loss(
    model: RichHistoryRanker,
    loader: DataLoader,
    loss_fn: nn.Module,
) -> float:
    model.eval()
    losses: list[float] = []

    with torch.no_grad():
        for batch in loader:
            logits = forward_from_batch(model, batch)
            labels = batch["label"]
            assert logits.shape == labels.shape
            loss = loss_fn(logits, labels)
            assert torch.isfinite(loss).item()
            losses.append(float(loss.item()))

    return sum(losses) / len(losses)


def test_bst_loss_decreases_on_tiny_easy_dataset() -> None:
    torch.manual_seed(0)

    dataset = make_dataset(max_seq_len=4)
    eval_loader = DataLoader(dataset, batch_size=4, shuffle=False)
    train_loader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = make_model(max_seq_len=4)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)

    initial_loss = mean_loss(model, eval_loader, loss_fn)

    epochs = 25
    for _ in range(epochs):
        for batch in train_loader:
            _ = train_one_step(model, batch, optimizer, loss_fn)

    final_loss = mean_loss(model, eval_loader, loss_fn)

    assert final_loss < initial_loss, (
        f"Loss did not decrease! Initial: {initial_loss:.4f}, "
        f"Final: {final_loss:.4f}"
    )