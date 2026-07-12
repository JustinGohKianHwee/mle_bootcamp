import pytest
import torch

from bootcamp.models.multimodal_projector import MultimodalItemProjector


def test_multimodal_projector_forward_shape() -> None:
    model = MultimodalItemProjector(
        modality_dim=4,
        output_dim=8,
        hidden_dim=16,
        dropout=0.0,
    )

    text = torch.randn(5, 4)
    image = torch.randn(5, 4)
    metadata = torch.randn(5, 4)

    out = model(text, image, metadata)

    assert out.shape == (5, 8)
    assert torch.isfinite(out).all()


def test_multimodal_projector_rejects_mismatched_shapes() -> None:
    model = MultimodalItemProjector(modality_dim=4, output_dim=8)

    with pytest.raises(ValueError, match="same shape"):
        model(
            torch.randn(5, 4),
            torch.randn(5, 4),
            torch.randn(5, 3),
        )


def test_multimodal_projector_rejects_bad_init_args() -> None:
    with pytest.raises(ValueError, match="modality_dim"):
        MultimodalItemProjector(modality_dim=0, output_dim=8)

    with pytest.raises(ValueError, match="output_dim"):
        MultimodalItemProjector(modality_dim=4, output_dim=0)

    with pytest.raises(ValueError, match="dropout"):
        MultimodalItemProjector(modality_dim=4, output_dim=8, dropout=1.0)


def test_end_to_end_style_allows_gradients_to_flow_into_inputs() -> None:
    """This simulates L_rec updating an upstream multimodal encoder.

    In a real model:
        text/image/metadata would be outputs of a trainable encoder.

    Here:
        we set requires_grad=True on the modality tensors to prove that
        gradients can flow through the projector into whatever produced them.
    """

    model = MultimodalItemProjector(
        modality_dim=4,
        output_dim=8,
        hidden_dim=16,
        dropout=0.0,
    )

    text = torch.randn(5, 4, requires_grad=True)
    image = torch.randn(5, 4, requires_grad=True)
    metadata = torch.randn(5, 4, requires_grad=True)

    out = model(text, image, metadata)
    loss = out.pow(2).mean()
    loss.backward()

    assert text.grad is not None
    assert image.grad is not None
    assert metadata.grad is not None

    assert torch.isfinite(text.grad).all()
    assert torch.isfinite(image.grad).all()
    assert torch.isfinite(metadata.grad).all()

    parameter_grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in parameter_grads)


def test_frozen_style_detach_blocks_gradients_to_inputs_but_trains_projector() -> None:
    """This simulates frozen multimodal embeddings.

    The raw modality tensors require grad, but we detach them before the
    recommender-side projection. Therefore L_rec trains the projector but
    cannot update the upstream encoder/features.
    """

    model = MultimodalItemProjector(
        modality_dim=4,
        output_dim=8,
        hidden_dim=16,
        dropout=0.0,
    )

    raw_text = torch.randn(5, 4, requires_grad=True)
    raw_image = torch.randn(5, 4, requires_grad=True)
    raw_metadata = torch.randn(5, 4, requires_grad=True)

    out = model(
        raw_text.detach(),
        raw_image.detach(),
        raw_metadata.detach(),
    )
    loss = out.pow(2).mean()
    loss.backward()

    assert raw_text.grad is None
    assert raw_image.grad is None
    assert raw_metadata.grad is None

    parameter_grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in parameter_grads)