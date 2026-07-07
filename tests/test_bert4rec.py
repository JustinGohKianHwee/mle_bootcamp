import pytest
import torch

from bootcamp.models.bert4rec import BERT4Rec
from bootcamp.training.losses import masked_item_loss


def make_model() -> BERT4Rec:
    return BERT4Rec(
        num_items=20,
        max_seq_len=5,
        d_model=16,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )


def test_bert4rec_output_shape() -> None:
    model = make_model()

    # mask_token_id defaults to num_items + 1 = 21
    input_ids = torch.tensor(
        [
            [0, 1, 2, 21, 4],
            [0, 0, 5, 6, 21],
        ],
        dtype=torch.long,
    )

    logits = model(input_ids)

    # valid token IDs are 0..21, so vocab_size = 22
    assert logits.shape == (2, 5, 22)
    assert torch.isfinite(logits).all()


def test_bert4rec_default_attention_mask_matches_explicit_mask() -> None:
    model = make_model()
    model.eval()

    input_ids = torch.tensor(
        [
            [0, 0, 5, 21, 7],
            [0, 3, 4, 21, 9],
        ],
        dtype=torch.long,
    )
    attention_mask = (input_ids != 0).long()

    with torch.no_grad():
        default_logits = model(input_ids)
        explicit_logits = model(input_ids, attention_mask=attention_mask)

    assert torch.allclose(default_logits, explicit_logits, atol=1e-6)


def test_bert4rec_loss_backprops_through_model() -> None:
    model = make_model()

    input_ids = torch.tensor(
        [
            [0, 1, 2, 21, 4],
            [0, 0, 5, 6, 21],
        ],
        dtype=torch.long,
    )

    labels = torch.full((2, 5), -100, dtype=torch.long)
    labels[0, 3] = 3
    labels[1, 4] = 7

    logits = model(input_ids)
    loss = masked_item_loss(logits, labels)

    assert loss.shape == ()
    assert torch.isfinite(loss)

    loss.backward()

    params_with_grad = [
        p for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert params_with_grad
    assert all(torch.isfinite(p.grad).all() for p in params_with_grad)


def test_bert4rec_blocks_are_bidirectional_not_causal() -> None:
    model = make_model()

    assert all(block.causal is False for block in model.blocks)


def test_bert4rec_padding_mask_makes_pad_token_values_irrelevant_for_real_positions() -> None:
    model = make_model()
    model.eval()

    attention_mask = torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.long)

    clean = torch.tensor([[0, 0, 5, 21, 7]], dtype=torch.long)

    # These first two tokens are marked as PAD by attention_mask.
    # Their token values should not affect logits at real positions.
    dirty = torch.tensor([[8, 9, 5, 21, 7]], dtype=torch.long)

    with torch.no_grad():
        clean_logits = model(clean, attention_mask=attention_mask)
        dirty_logits = model(dirty, attention_mask=attention_mask)

    real_positions = attention_mask.bool()

    assert torch.allclose(
        clean_logits[real_positions],
        dirty_logits[real_positions],
        atol=1e-6,
    )


def test_bert4rec_rejects_bad_input_shape() -> None:
    model = make_model()

    input_ids = torch.tensor([1, 2, 3], dtype=torch.long)

    with pytest.raises(ValueError, match="input_ids"):
        model(input_ids)


def test_bert4rec_rejects_non_long_input() -> None:
    model = make_model()

    input_ids = torch.ones(2, 5, dtype=torch.float32)

    with pytest.raises(TypeError, match="torch.long"):
        model(input_ids)


def test_bert4rec_rejects_too_long_sequence() -> None:
    model = make_model()

    input_ids = torch.ones(2, 6, dtype=torch.long)

    with pytest.raises(ValueError, match="exceeds"):
        model(input_ids)


def test_bert4rec_rejects_token_outside_vocab() -> None:
    model = make_model()

    # vocab_size is 22, so max valid token id is 21.
    input_ids = torch.tensor([[1, 2, 22, 3, 4]], dtype=torch.long)

    with pytest.raises(ValueError, match="vocab_size"):
        model(input_ids)


def test_bert4rec_rejects_attention_mask_shape_mismatch() -> None:
    model = make_model()

    input_ids = torch.tensor([[0, 0, 5, 21, 7]], dtype=torch.long)
    bad_attention_mask = torch.tensor([[0, 1, 1]], dtype=torch.long)

    with pytest.raises(ValueError, match="attention_mask"):
        model(input_ids, attention_mask=bad_attention_mask)


def test_bert4rec_rejects_empty_sequence() -> None:
    model = make_model()

    input_ids = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError, match="seq_len"):
        model(input_ids)


def test_bert4rec_rejects_invalid_attention_mask_values() -> None:
    model = make_model()

    input_ids = torch.tensor([[0, 0, 5, 21, 7]], dtype=torch.long)
    bad_attention_mask = torch.tensor([[0, 0, 1, 2, 1]], dtype=torch.long)

    with pytest.raises(ValueError, match="0/1"):
        model(input_ids, attention_mask=bad_attention_mask)