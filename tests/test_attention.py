import pytest
import torch
import torch.nn.functional as F

from bootcamp.models.attention import (
    MultiHeadAttention,
    causal_mask,
    scaled_dot_product_attention,
)


def test_scaled_dot_product_attention_output_shape():
    q = torch.randn(2, 4, 5, 8)
    k = torch.randn(2, 4, 5, 8)
    v = torch.randn(2, 4, 5, 8)

    out = scaled_dot_product_attention(q, k, v)

    assert out.shape == (2, 4, 5, 8)


def test_scaled_dot_product_attention_matches_torch_reference():
    torch.manual_seed(0)

    q = torch.randn(2, 4, 5, 8)
    k = torch.randn(2, 4, 5, 8)
    v = torch.randn(2, 4, 5, 8)
    mask = causal_mask(5, device=q.device, dtype=q.dtype)

    actual = scaled_dot_product_attention(q, k, v, mask=mask)
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_causal_mask_shape_and_values():
    mask = causal_mask(4)

    assert mask.shape == (1, 1, 4, 4)

    expected = torch.tensor(
        [
            [0.0, float("-inf"), float("-inf"), float("-inf")],
            [0.0, 0.0, float("-inf"), float("-inf")],
            [0.0, 0.0, 0.0, float("-inf")],
            [0.0, 0.0, 0.0, 0.0],
        ]
    ).view(1, 1, 4, 4)

    assert torch.equal(mask, expected)


def test_causal_mask_device_and_dtype_cpu():
    mask = causal_mask(4, device=torch.device("cpu"), dtype=torch.float32)

    assert mask.device.type == "cpu"
    assert mask.dtype == torch.float32
    assert mask.shape == (1, 1, 4, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_causal_mask_device_and_dtype_cuda():
    device = torch.device("cuda")
    mask = causal_mask(4, device=device, dtype=torch.float32)

    assert mask.device.type == "cuda"
    assert mask.dtype == torch.float32
    assert mask.shape == (1, 1, 4, 4)


def test_multi_head_attention_self_attention_shape():
    torch.manual_seed(0)

    mha = MultiHeadAttention(d_model=32, num_heads=4)
    x = torch.randn(2, 5, 32)

    out = mha(x, x, x)

    assert out.shape == (2, 5, 32)


def test_multi_head_attention_with_causal_mask_shape():
    torch.manual_seed(0)

    mha = MultiHeadAttention(d_model=32, num_heads=4)
    x = torch.randn(2, 5, 32)
    mask = causal_mask(5, device=x.device, dtype=x.dtype)

    out = mha(x, x, x, mask=mask)

    assert out.shape == (2, 5, 32)


def test_multi_head_attention_cross_attention_shape():
    torch.manual_seed(0)

    mha = MultiHeadAttention(d_model=32, num_heads=4)

    q = torch.randn(2, 3, 32)
    k = torch.randn(2, 7, 32)
    v = torch.randn(2, 7, 32)

    out = mha(q, k, v)

    assert out.shape == (2, 3, 32)


def test_multi_head_attention_rejects_invalid_head_count():
    with pytest.raises(AssertionError):
        MultiHeadAttention(d_model=30, num_heads=8)


def test_causal_mask_prevents_future_leakage():
    torch.manual_seed(0)

    mha = MultiHeadAttention(d_model=32, num_heads=4)
    x = torch.randn(2, 5, 32)
    mask = causal_mask(5, device=x.device, dtype=x.dtype)

    out_before = mha(x, x, x, mask=mask)

    x_changed = x.clone()
    x_changed[:, -1, :] += 1000.0

    out_after = mha(x_changed, x_changed, x_changed, mask=mask)

    assert torch.allclose(out_before[:, :-1, :], out_after[:, :-1, :], atol=1e-5)