import pytest
import torch

from bootcamp.models.transformer import (
    SequentialTransformerRecommender,
    TransformerEncoderBlock,
    padding_attention_mask,
)


def test_padding_attention_mask_shape_and_values() -> None:
    attention_mask = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)

    additive = padding_attention_mask(attention_mask, dtype=torch.float32)

    assert additive.shape == (1, 1, 4, 4)

    blocked = torch.finfo(torch.float32).min

    expected = torch.tensor(
        [
            [
                [
                    [0.0, 0.0, 0.0, 0.0],          # PAD query row: not blocked here
                    [0.0, 0.0, 0.0, 0.0],          # PAD query row: not blocked here
                    [blocked, blocked, 0.0, 0.0],  # real query blocks PAD keys
                    [blocked, blocked, 0.0, 0.0],  # real query blocks PAD keys
                ]
            ]
        ],
        dtype=torch.float32,
    )

    assert torch.equal(additive, expected)


def test_padding_attention_mask_rejects_bad_shape() -> None:
    bad_mask = torch.tensor([0, 1, 1], dtype=torch.long)

    with pytest.raises(ValueError, match="attention_mask"):
        padding_attention_mask(bad_mask, dtype=torch.float32)


def test_padding_attention_mask_rejects_float_mask() -> None:
    bad_mask = torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float32)

    with pytest.raises(TypeError, match="bool/int"):
        padding_attention_mask(bad_mask, dtype=torch.float32)


def test_transformer_block_with_left_padding_mask_is_finite_causal() -> None:
    block = TransformerEncoderBlock(
        d_model=16,
        num_heads=4,
        d_ff=32,
        dropout=0.0,
        causal=True,
    )

    x = torch.randn(2, 5, 16)
    attention_mask = torch.tensor(
        [
            [0, 0, 0, 1, 1],
            [0, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    out = block(x, attention_mask=attention_mask)

    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_transformer_block_zeroes_pad_hidden_states() -> None:
    block = TransformerEncoderBlock(
        d_model=16,
        num_heads=4,
        d_ff=32,
        dropout=0.0,
        causal=False,
    )

    x = torch.randn(1, 5, 16)
    attention_mask = torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.long)

    out = block(x, attention_mask=attention_mask)

    pad_positions = attention_mask == 0

    assert torch.allclose(
        out[pad_positions],
        torch.zeros_like(out[pad_positions]),
        atol=1e-6,
    )


def test_transformer_block_rejects_attention_mask_shape_mismatch() -> None:
    block = TransformerEncoderBlock(
        d_model=16,
        num_heads=4,
        d_ff=32,
        dropout=0.0,
        causal=False,
    )

    x = torch.randn(2, 5, 16)
    bad_attention_mask = torch.ones(2, 4, dtype=torch.long)

    with pytest.raises(ValueError, match="attention_mask"):
        block(x, attention_mask=bad_attention_mask)


def test_sequential_transformer_with_left_padding_mask_is_finite() -> None:
    model = SequentialTransformerRecommender(
        num_items=30,
        d_model=16,
        num_heads=4,
        d_ff=32,
        max_seq_len=5,
        num_layers=1,
        dropout=0.0,
        padding_idx=0,
    )

    item_ids = torch.tensor([[0, 0, 0, 3, 4]], dtype=torch.long)
    attention_mask = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.long)

    logits = model(item_ids, attention_mask=attention_mask)

    assert logits.shape == (1, 5, 30)
    assert torch.isfinite(logits).all()


def test_sequential_transformer_padding_mask_makes_pad_token_values_irrelevant() -> None:
    model = SequentialTransformerRecommender(
        num_items=30,
        d_model=16,
        num_heads=4,
        d_ff=32,
        max_seq_len=5,
        num_layers=1,
        dropout=0.0,
        padding_idx=0,
    )
    model.eval()

    attention_mask = torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.long)

    clean = torch.tensor([[0, 0, 3, 4, 5]], dtype=torch.long)

    # First two tokens are marked PAD, so their token values should not affect
    # logits at real positions.
    dirty = torch.tensor([[9, 8, 3, 4, 5]], dtype=torch.long)

    with torch.no_grad():
        clean_logits = model(clean, attention_mask=attention_mask)
        dirty_logits = model(dirty, attention_mask=attention_mask)

    real_positions = attention_mask.bool()

    assert torch.allclose(
        clean_logits[real_positions],
        dirty_logits[real_positions],
        atol=1e-6,
    )


def test_sequential_transformer_rejects_attention_mask_shape_mismatch() -> None:
    model = SequentialTransformerRecommender(
        num_items=30,
        d_model=16,
        num_heads=4,
        d_ff=32,
        max_seq_len=5,
        num_layers=1,
        dropout=0.0,
        padding_idx=0,
    )

    item_ids = torch.tensor([[0, 0, 3, 4, 5]], dtype=torch.long)
    bad_attention_mask = torch.tensor([[0, 1, 1]], dtype=torch.long)

    with pytest.raises(ValueError, match="attention_mask"):
        model(item_ids, attention_mask=bad_attention_mask)