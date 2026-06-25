"""Scaled dot-product & multi-head attention (Day 1–2).

MANUAL-FIRST: implement these yourself; ask Claude for review, not the solution
(prompts/claude_no_autopilot_review.md).

Reference math:
    Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d_k)) V

Shapes (convention used across this repo):
    Q, K, V : (B, H, T, d_k)
    mask    : (B, 1, T, T) or (1, 1, T, T), additive (-inf to block)  [optional]
    output  : (B, H, T, d_k)
"""

from __future__ import annotations


def scaled_dot_product_attention(q, k, v, mask=None):
    """Compute scaled dot-product attention.

    TODO(Day 1):
      1. scores = q @ k.transpose(-2, -1) / sqrt(d_k)
      2. if mask is not None: scores = scores + mask    # additive -inf where blocked
      3. attn = softmax(scores, dim=-1)
      4. return attn @ v
    Remember: softmax over the *key* (last) dimension; keep it numerically stable.
    """
    raise NotImplementedError("TODO(Day 1): implement scaled_dot_product_attention")


def causal_mask(seq_len: int):
    """Return an additive causal mask of shape (1, 1, seq_len, seq_len).

    TODO(Day 1): upper-triangular (excluding diagonal) set to -inf, 0 elsewhere, so each
    position can only attend to itself and earlier positions.
    """
    raise NotImplementedError("TODO(Day 1): implement causal_mask")


class MultiHeadAttention:
    """Multi-head attention module (Day 2).

    TODO(Day 2): subclass torch.nn.Module; project to Q/K/V, split into H heads,
    apply scaled_dot_product_attention, concat heads, output projection.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 2): implement MultiHeadAttention")
