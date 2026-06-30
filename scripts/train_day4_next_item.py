from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from bootcamp.data.sequence_dataset import NextItemDataset
from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate_synthetic_sessions
from bootcamp.models.transformer import SequentialTransformerRecommender
from bootcamp.training.losses import next_item_loss


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    config = EcommerceConfig(
        n_users=2_000,
        n_items=500,
        n_categories=20,
        avg_events_per_user=30,
        seed=42,
    )

    max_len = 30
    batch_size = 64

    sessions = generate_synthetic_sessions(
        config,
        min_len=10,
        max_len=max_len + 1,
        preferred_category_prob=0.85,
    )

    dataset = NextItemDataset(
        sessions=sessions,
        max_len=max_len,
        pad_id=0,
    )
    dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
        )

    vocab_size = config.n_items + 1  # +1 because 0 is PAD

    model = SequentialTransformerRecommender(
        num_items=vocab_size,
        max_seq_len=max_len,
        d_model=64,
        num_heads=4,
        num_layers=2,
        d_ff=256,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=0.01,
    )

    model.train()

    num_epochs = 5

    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            target_ids = batch["target_ids"].to(device)

            logits = model(input_ids)
            loss = next_item_loss(logits, target_ids, pad_id=0)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        print(f"epoch={epoch} avg_loss={avg_loss:.4f}")

    if torch.cuda.is_available():
        print(f"cuda memory allocated MB: {torch.cuda.memory_allocated() / 1e6:.1f}")
        print(f"cuda memory reserved MB:  {torch.cuda.memory_reserved() / 1e6:.1f}")


if __name__ == "__main__":
    main()