from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.utils.data import DataLoader

from bootcamp.data.sequence_dataset import MaskedItemDataset
from bootcamp.models.bert4rec import BERT4Rec
from bootcamp.training.losses import masked_item_loss


BatchDict = dict[str, torch.Tensor]


def collate_masked_item_batch(
    examples: list[Mapping[str, torch.Tensor]],
) -> BatchDict:
    return {
        "input_ids": torch.stack([ex["input_ids"] for ex in examples], dim=0),
        "labels": torch.stack([ex["labels"] for ex in examples], dim=0),
        "attention_mask": torch.stack([ex["attention_mask"] for ex in examples], dim=0),
    }


def make_tiny_sequences() -> list[list[int]]:
    # Repeated synthetic behavior patterns.
    # This is intentionally tiny so the model can overfit in a smoke test.
    return [
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5],
        [2, 3, 4, 5, 6],
        [2, 3, 4, 5, 6],
        [2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11],
        [7, 8, 9, 10, 11],
        [7, 8, 9, 10, 11],
        [8, 9, 10, 11, 12],
        [8, 9, 10, 11, 12],
        [8, 9, 10, 11, 12],
    ]


def make_dataset() -> MaskedItemDataset:
    return MaskedItemDataset(
        sequences=make_tiny_sequences(),
        num_items=20,
        max_seq_len=5,
        mask_prob=0.4,
        seed=123,
    )


def make_model() -> BERT4Rec:
    return BERT4Rec(
        num_items=20,
        max_seq_len=5,
        d_model=32,
        num_heads=4,
        num_layers=2,
        d_ff=64,
        dropout=0.0,
    )


def test_bert4rec_training_smoke_loss_decreases() -> None:
    torch.manual_seed(0)

    dataset = make_dataset()

    loader = DataLoader(
        dataset,
        batch_size=len(dataset),
        shuffle=False,
        collate_fn=collate_masked_item_batch,
    )

    batch = next(iter(loader))

    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    losses: list[float] = []

    model.train()

    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)

        logits = model(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )

        loss = masked_item_loss(logits, batch["labels"])

        assert torch.isfinite(loss)

        loss.backward()

        for parameter in model.parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all()

        optimizer.step()

        losses.append(float(loss.detach()))

    first_loss = losses[0]
    last_loss = losses[-1]

    assert last_loss < first_loss


def test_bert4rec_training_smoke_updates_parameters() -> None:
    torch.manual_seed(0)

    dataset = make_dataset()
    batch = collate_masked_item_batch([dataset[i] for i in range(len(dataset))])

    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    logits = model(
        batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    loss = masked_item_loss(logits, batch["labels"])

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    after = {
        name: parameter.detach()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    changed = [
        name
        for name in before
        if not torch.allclose(before[name], after[name])
    ]

    assert changed