import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from bootcamp.models.attention import scaled_dot_product_attention, causal_mask
from bootcamp.models.transformer import SequentialTransformerRecommender


def make_tiny_model():
    return SequentialTransformerRecommender(
        num_items=100,
        d_model=32,
        num_heads=4,
        d_ff=128,
        max_seq_len=10,
        num_layers=1,
        dropout=0.0,
        padding_idx=0,
    )


def make_tiny_batch():
    """
    inputs:  (B, T)
    targets: (B, T)

    Each position predicts the next item id.
    """
    inputs = torch.tensor(
        [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
        ],
        dtype=torch.long,
    )

    targets = torch.tensor(
        [
            [2, 3, 4, 5],
            [6, 7, 8, 9],
        ],
        dtype=torch.long,
    )

    return inputs, targets


def compute_next_item_loss(model, inputs, targets):
    """
    logits:  (B, T, vocab_size)
    targets: (B, T)

    CrossEntropyLoss expects:
    logits:  (B*T, vocab_size)
    targets: (B*T,)
    """
    logits = model(inputs)
    batch_size, seq_len, vocab_size = logits.shape

    criterion = nn.CrossEntropyLoss()

    loss = criterion(
        logits.reshape(batch_size * seq_len, vocab_size),
        targets.reshape(batch_size * seq_len),
    )

    return loss


def test_one_training_step_changes_parameters():
    torch.manual_seed(0)

    model = make_tiny_model()
    model.train()

    inputs, targets = make_tiny_batch()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Pick one parameter that should definitely receive gradients.
    param_before = model.item_emb.weight.detach().clone()

    loss = compute_next_item_loss(model, inputs, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    param_after = model.item_emb.weight.detach().clone()

    assert not torch.allclose(param_before, param_after)


def test_eval_no_grad_outputs_do_not_require_grad():
    torch.manual_seed(0)

    model = make_tiny_model()
    model.eval()

    inputs, _ = make_tiny_batch()

    with torch.no_grad():
        logits = model(inputs)

    assert logits.requires_grad is False
    assert logits.shape == (2, 4, 100)
    assert torch.isfinite(logits).all()


def test_training_loss_decreases_over_tiny_synthetic_run():
    torch.manual_seed(0)

    model = make_tiny_model()
    model.train()

    inputs, targets = make_tiny_batch()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    losses = []

    for _ in range(20):
        loss = compute_next_item_loss(model, inputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    first_loss = losses[0]
    last_loss = losses[-1]

    assert last_loss < first_loss


def test_manual_attention_matches_sdpa_noncausal():
    torch.manual_seed(0)

    batch_size = 2
    num_heads = 4
    seq_len = 5
    head_dim = 8

    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim)

    manual_out = scaled_dot_product_attention(
        q,
        k,
        v,
        mask=None,
    )

    sdpa_out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
    )

    assert manual_out.shape == sdpa_out.shape
    assert torch.allclose(manual_out, sdpa_out, atol=1e-5)


def test_manual_attention_matches_sdpa_causal():
    torch.manual_seed(0)

    batch_size = 2
    num_heads = 4
    seq_len = 5
    head_dim = 8

    q = torch.randn(batch_size, num_heads, seq_len, head_dim)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim)

    mask = causal_mask(
        seq_len,
        device=q.device,
        dtype=q.dtype,
    )

    manual_out = scaled_dot_product_attention(
        q,
        k,
        v,
        mask=mask,
    )

    sdpa_out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=True,
    )

    assert manual_out.shape == sdpa_out.shape
    assert torch.allclose(manual_out, sdpa_out, atol=1e-5)


def test_day5_tiny_training_step_on_cuda():
    torch.manual_seed(0)

    device = torch.device("cuda")

    model = make_tiny_model().to(device)
    model.train()

    inputs, targets = make_tiny_batch()
    inputs = inputs.to(device)
    targets = targets.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    loss = compute_next_item_loss(model, inputs, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert next(model.parameters()).device.type == "cuda"