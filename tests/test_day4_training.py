import torch
from torch.utils.data import DataLoader

from bootcamp.data.sequence_dataset import NextItemDataset
from bootcamp.data.synthetic_ecommerce import EcommerceConfig, generate_synthetic_sessions
from bootcamp.models.transformer import SequentialTransformerRecommender
from bootcamp.training.losses import next_item_loss


def test_day4_training_step_runs_and_loss_is_finite():
    torch.manual_seed(42)

    config = EcommerceConfig(
        n_users=32,
        n_items=20,
        n_categories=4,
        avg_events_per_user=8,
        seed=42,
    )

    max_len = 6
    sessions = generate_synthetic_sessions(
        config,
        min_len=max_len + 1,
        max_len=max_len + 1,
        preferred_category_prob=1.0,
    )

    dataset = NextItemDataset(
        sessions=sessions,
        max_len=max_len,
        pad_id=0,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
    )

    vocab_size = config.n_items + 1  # +1 because 0 is PAD.

    model = SequentialTransformerRecommender(
        num_items=vocab_size,
        max_seq_len=max_len,
        d_model=32,
        num_heads=4,
        num_layers=1,
        d_ff=64,
        dropout=0.0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    batch = next(iter(dataloader))
    input_ids = batch["input_ids"]
    target_ids = batch["target_ids"]

    model.train()

    logits = model(input_ids)
    loss = next_item_loss(logits, target_ids, pad_id=0)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_day4_tiny_model_can_overfit_repeated_sessions():
    torch.manual_seed(42)

    max_len = 5

    # Very easy deterministic task:
    # input:  [1, 2, 3, 4, 5]
    # target: [2, 3, 4, 5, 6]
    sessions = [[1, 2, 3, 4, 5, 6] for _ in range(64)]

    dataset = NextItemDataset(
        sessions=sessions,
        max_len=max_len,
        pad_id=0,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
    )

    vocab_size = 7  # IDs 0..6, where 0 is PAD.

    model = SequentialTransformerRecommender(
        num_items=vocab_size,
        max_seq_len=max_len,
        d_model=32,
        num_heads=4,
        num_layers=1,
        d_ff=64,
        dropout=0.0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    fixed_batch = next(iter(DataLoader(dataset, batch_size=16, shuffle=False)))
    fixed_input_ids = fixed_batch["input_ids"]
    fixed_target_ids = fixed_batch["target_ids"]

    model.train()

    with torch.no_grad():
        initial_loss = next_item_loss(
            model(fixed_input_ids),
            fixed_target_ids,
            pad_id=0,
        ).item()

    num_steps = 40
    step = 0

    while step < num_steps:
        for batch in dataloader:
            input_ids = batch["input_ids"]
            target_ids = batch["target_ids"]

            logits = model(input_ids)
            loss = next_item_loss(logits, target_ids, pad_id=0)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            step += 1
            if step >= num_steps:
                break

    with torch.no_grad():
        final_loss = next_item_loss(
            model(fixed_input_ids),
            fixed_target_ids,
            pad_id=0,
        ).item()

    assert final_loss < initial_loss