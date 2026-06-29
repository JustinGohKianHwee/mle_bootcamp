import torch
import torch.nn as nn
import pytest

from bootcamp.models.transformer import TransformerEncoderBlock, SequentialTransformerRecommender

def test_transformer_block_preserves_shape():
    block = TransformerEncoderBlock(
        d_model=32,
        num_heads=4,
        d_ff=128,
        dropout=0.0,
        causal=True,
    )

    x = torch.randn(2, 5, 32)
    out = block(x)

    assert out.shape == x.shape


def test_transformer_block_backward_pass():
    block = TransformerEncoderBlock(
        d_model=32,
        num_heads=4,
        d_ff=128,
        dropout=0.0,
        causal=True,
    )

    x = torch.randn(2, 5, 32, requires_grad=True)
    out = block(x)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

def test_transformer_block_causal_prevents_future_leakage():
    torch.manual_seed(0)

    block = TransformerEncoderBlock(
        d_model=32,
        num_heads=4,
        d_ff=128,
        dropout=0.0,
        causal=True,
    )
    block.eval()

    x1 = torch.randn(2, 5, 32)
    x2 = x1.clone()

    # Change only future positions after index 2
    x2[:, 3:, :] = torch.randn_like(x2[:, 3:, :]) * 10.0

    out1 = block(x1)
    out2 = block(x2)

    # Positions 0, 1, 2 should be unchanged because they cannot attend to positions 3, 4
    assert torch.allclose(out1[:, :3, :], out2[:, :3, :], atol=1e-5)

def test_transformer_block_non_causal_allows_future_information():
    torch.manual_seed(0)

    block = TransformerEncoderBlock(
        d_model=32,
        num_heads=4,
        d_ff=128,
        dropout=0.0,
        causal=False,
    )
    block.eval()

    x1 = torch.randn(2, 5, 32)
    x2 = x1.clone()

    # Change only future positions after index 2
    x2[:, 3:, :] = torch.randn_like(x2[:, 3:, :]) * 10.0

    out1 = block(x1)
    out2 = block(x2)

    # Without causal masking, earlier positions are allowed to attend to positions 3 and 4.
    assert not torch.allclose(out1[:, :3, :], out2[:, :3, :], atol=1e-5)


def test_sequential_recommender_output_shape():
    model = SequentialTransformerRecommender(
        num_items=100,
        d_model=32,
        num_heads=4,
        d_ff=128,
        max_seq_len=10,
        num_layers=2,
        dropout=0.0,
        padding_idx=0,
    )

    item_ids = torch.tensor([
        [1, 2, 3, 4],
        [5, 6, 7, 0],
    ])

    logits = model(item_ids)

    assert logits.shape == (2, 4, 100)

def test_sequential_recommender_rejects_sequence_too_long():
    model = SequentialTransformerRecommender(
        num_items=100,
        d_model=32,
        num_heads=4,
        d_ff=128,
        max_seq_len=3,
        num_layers=1,
        dropout=0.0,
        padding_idx=0,
    )

    item_ids = torch.tensor([
        [1, 2, 3, 4],
    ])

    with pytest.raises(ValueError):
        model(item_ids)

def test_sequential_recommender_cross_entropy_loss():
    model = SequentialTransformerRecommender(
        num_items=100,
        d_model=32,
        num_heads=4,
        d_ff=128,
        max_seq_len=10,
        num_layers=1,
        dropout=0.0,
        padding_idx=0,
    )

    inputs = torch.tensor([
        [1, 2, 3],
        [4, 5, 6],
    ])

    targets = torch.tensor([
        [2, 3, 4],
        [5, 6, 7],
    ])

    logits = model(inputs)

    batch_size, seq_len, num_items = logits.shape

    criterion = nn.CrossEntropyLoss()
    loss = criterion(
        logits.reshape(batch_size * seq_len, num_items),
        targets.reshape(batch_size * seq_len),
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)

def test_sequential_recommender_handles_padding_idx():
    model = SequentialTransformerRecommender(
        num_items=100,
        d_model=32,
        num_heads=4,
        d_ff=128,
        max_seq_len=10,
        num_layers=1,
        dropout=0.0,
        padding_idx=0,
    )

    item_ids = torch.tensor([
        [1, 2, 0, 0],
        [3, 4, 5, 0],
    ])

    logits = model(item_ids)

    assert logits.shape == (2, 4, 100)
    assert torch.isfinite(logits).all()

def test_sequential_recommender_optimization_step_changes_parameters():
    torch.manual_seed(0)

    model = SequentialTransformerRecommender(
        num_items=100,
        d_model=32,
        num_heads=4,
        d_ff=128,
        max_seq_len=10,
        num_layers=1,
        dropout=0.0,
        padding_idx=0,
    )

    inputs = torch.tensor([
        [1, 2, 3],
        [4, 5, 6],
    ])

    targets = torch.tensor([
        [2, 3, 4],
        [5, 6, 7],
    ])

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    params_before = [
        param.detach().clone()
        for param in model.parameters()
        if param.requires_grad
    ]

    logits = model(inputs)
    batch_size, seq_len, num_items = logits.shape

    loss = criterion(
        logits.reshape(batch_size * seq_len, num_items),
        targets.reshape(batch_size * seq_len),
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    params_after = [
        param.detach().clone()
        for param in model.parameters()
        if param.requires_grad
    ]

    changed = [
        not torch.allclose(before, after)
        for before, after in zip(params_before, params_after)
    ]

    assert any(changed)