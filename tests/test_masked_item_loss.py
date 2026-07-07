import pytest
import torch
import torch.nn.functional as F

from bootcamp.training.losses import masked_item_loss


def test_masked_item_loss_matches_cross_entropy_on_supervised_positions() -> None:
    logits = torch.tensor(
        [
            [
                [0.1, 0.2, 0.3, 0.4],
                [1.0, 2.0, 3.0, 4.0],
                [4.0, 3.0, 2.0, 1.0],
            ]
        ],
        dtype=torch.float32,
    )

    labels = torch.tensor(
        [
            [-100, 3, 0],
        ],
        dtype=torch.long,
    )

    loss = masked_item_loss(logits, labels)

    expected_logits = torch.stack([logits[0, 1], logits[0, 2]], dim=0)
    expected_labels = torch.tensor([3, 0], dtype=torch.long)

    expected = F.cross_entropy(expected_logits, expected_labels)

    assert torch.allclose(loss, expected)


def test_masked_item_loss_ignores_unmasked_positions() -> None:
    logits = torch.randn(2, 4, 10)

    labels = torch.full((2, 4), -100, dtype=torch.long)
    labels[0, 2] = 5
    labels[1, 3] = 7

    loss = masked_item_loss(logits, labels)

    expected_logits = torch.stack([logits[0, 2], logits[1, 3]], dim=0)
    expected_labels = torch.tensor([5, 7], dtype=torch.long)

    expected = F.cross_entropy(expected_logits, expected_labels)

    assert torch.allclose(loss, expected)


def test_masked_item_loss_returns_scalar() -> None:
    logits = torch.randn(2, 5, 12)
    labels = torch.full((2, 5), -100, dtype=torch.long)
    labels[0, 1] = 3

    loss = masked_item_loss(logits, labels)

    assert loss.shape == ()
    assert torch.isfinite(loss)


def test_masked_item_loss_backpropagates() -> None:
    logits = torch.randn(2, 5, 12, requires_grad=True)
    labels = torch.full((2, 5), -100, dtype=torch.long)
    labels[0, 1] = 3
    labels[1, 4] = 8

    loss = masked_item_loss(logits, labels)
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_masked_item_loss_rejects_bad_logits_shape() -> None:
    logits = torch.randn(2, 5)
    labels = torch.zeros(2, 5, dtype=torch.long)

    with pytest.raises(ValueError, match="logits"):
        masked_item_loss(logits, labels)


def test_masked_item_loss_rejects_bad_labels_shape() -> None:
    logits = torch.randn(2, 5, 10)
    labels = torch.zeros(2, 5, 1, dtype=torch.long)

    with pytest.raises(ValueError, match="labels"):
        masked_item_loss(logits, labels)


def test_masked_item_loss_rejects_shape_mismatch() -> None:
    logits = torch.randn(2, 5, 10)
    labels = torch.zeros(2, 4, dtype=torch.long)

    with pytest.raises(ValueError, match="shape"):
        masked_item_loss(logits, labels)


def test_masked_item_loss_rejects_non_float_logits() -> None:
    logits = torch.ones(2, 5, 10, dtype=torch.long)
    labels = torch.zeros(2, 5, dtype=torch.long)

    with pytest.raises(TypeError, match="floating"):
        masked_item_loss(logits, labels)


def test_masked_item_loss_rejects_non_long_labels() -> None:
    logits = torch.randn(2, 5, 10)
    labels = torch.zeros(2, 5, dtype=torch.float32)

    with pytest.raises(TypeError, match="torch.long"):
        masked_item_loss(logits, labels)


def test_masked_item_loss_rejects_no_supervised_positions() -> None:
    logits = torch.randn(2, 5, 10)
    labels = torch.full((2, 5), -100, dtype=torch.long)

    with pytest.raises(ValueError, match="supervised"):
        masked_item_loss(logits, labels)


def test_masked_item_loss_supports_custom_ignore_index() -> None:
    logits = torch.randn(1, 4, 8)

    labels = torch.tensor(
        [[-1, -1, 3, -1]],
        dtype=torch.long,
    )

    loss = masked_item_loss(logits, labels, ignore_index=-1)

    expected = F.cross_entropy(
        logits[:, 2, :],
        torch.tensor([3], dtype=torch.long),
    )

    assert torch.allclose(loss, expected)