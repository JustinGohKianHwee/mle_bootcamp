"""Lightweight tensor-shape helpers for tests and assertions.

Works on anything with a ``.shape`` attribute (torch.Tensor, numpy.ndarray), so it needs
no heavy imports. Use a sentinel for "any size" on a dimension.
"""

from __future__ import annotations

from typing import Any, Sequence

# Sentinel meaning "this dimension can be any size".
ANY = -1


def describe(x: Any) -> str:
    """Return a short string describing an array/tensor's shape and dtype (best effort)."""
    shape = tuple(getattr(x, "shape", ()))
    dtype = getattr(x, "dtype", type(x).__name__)
    return f"shape={shape}, dtype={dtype}"


def assert_shape(x: Any, expected: Sequence[int], name: str = "tensor") -> None:
    """Assert that ``x.shape`` matches ``expected``.

    Use :data:`ANY` (-1) for dimensions whose size doesn't matter.

    Examples
    --------
    >>> import numpy as np
    >>> assert_shape(np.zeros((4, 8)), (ANY, 8))   # ok: batch can be anything
    """
    actual = tuple(getattr(x, "shape", ()))
    expected = tuple(expected)

    if len(actual) != len(expected):
        raise AssertionError(
            f"{name}: rank mismatch — expected {len(expected)} dims {expected}, "
            f"got {len(actual)} dims {actual}"
        )

    for i, (a, e) in enumerate(zip(actual, expected)):
        if e != ANY and a != e:
            raise AssertionError(
                f"{name}: dim {i} mismatch — expected {e}, got {a} (full shape {actual})"
            )
