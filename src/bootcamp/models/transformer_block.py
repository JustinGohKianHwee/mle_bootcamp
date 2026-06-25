"""Transformer block: residual + norm + MHA + MLP (Day 2).

MANUAL-FIRST. Pre-norm block (modern default):
    x = x + MHA(Norm(x))
    x = x + MLP(Norm(x))

Shapes: (B, T, D) in and out.
"""

from __future__ import annotations


class FeedForward:
    """Position-wise MLP: Linear(D, d_ff) -> GELU -> Linear(d_ff, D), d_ff usually 4*D.

    TODO(Day 2): implement as torch.nn.Module.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 2): implement FeedForward")


class TransformerBlock:
    """A single pre-norm transformer block (MHA + FFN with residuals).

    TODO(Day 2): compose MultiHeadAttention + FeedForward + two LayerNorms + residuals.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 2): implement TransformerBlock")


class TinyTransformer:
    """Embedding + N transformer blocks + head — the tiny model trained on CUDA (Day 2).

    TODO(Day 2): token embedding (+ positional info on Day 3), stack of TransformerBlock,
    final norm + output projection.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(Day 2): implement TinyTransformer")
