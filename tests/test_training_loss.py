import torch
import pytest

from bootcamp.training.losses import next_item_loss


def test_next_item_loss_returns_scalar_finite_loss():
    logits = torch.randn(2, 3, 5)
    target_ids = torch.tensor(
        [
            [1, 2, 3],
            [0, 4, 1],
        ],
        dtype=torch.long,
    )

    loss = next_item_loss(logits, target_ids, pad_id=0)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_next_item_loss_ignores_pad_targets():
    logits_a = torch.randn(1, 3, 5)
    logits_b = logits_a.clone()

    target_ids = torch.tensor([[0, 2, 3]], dtype=torch.long)

    # Change logits only at the padded target position.
    logits_b[0, 0, :] = torch.randn(5) * 100

    loss_a = next_item_loss(logits_a, target_ids, pad_id=0)
    loss_b = next_item_loss(logits_b, target_ids, pad_id=0)

    assert torch.allclose(loss_a, loss_b)


def test_next_item_loss_changes_when_non_pad_logits_change():
    logits_a = torch.randn(1, 3, 5)
    logits_b = logits_a.clone()

    target_ids = torch.tensor([[0, 2, 3]], dtype=torch.long)

    # Change logits at a real target position.
    logits_b[0, 1, :] = torch.randn(5) * 100

    loss_a = next_item_loss(logits_a, target_ids, pad_id=0)
    loss_b = next_item_loss(logits_b, target_ids, pad_id=0)

    assert not torch.allclose(loss_a, loss_b)


def test_next_item_loss_rejects_wrong_logit_shape():
    logits = torch.randn(2, 3)
    target_ids = torch.ones(2, 3, dtype=torch.long)

    with pytest.raises(ValueError, match="logits must have shape"):
        next_item_loss(logits, target_ids)


def test_next_item_loss_rejects_wrong_target_shape():
    logits = torch.randn(2, 3, 5)
    target_ids = torch.ones(2, 3, 1, dtype=torch.long)

    with pytest.raises(ValueError, match="target_ids must have shape"):
        next_item_loss(logits, target_ids)


def test_next_item_loss_rejects_mismatched_batch_or_seq_len():
    logits = torch.randn(2, 3, 5)
    target_ids = torch.ones(2, 4, dtype=torch.long)

    with pytest.raises(ValueError, match="target_ids shape must match"):
        next_item_loss(logits, target_ids)