"""Tests for the shape helpers in bootcamp.utils.shapes."""

import pytest

from bootcamp.utils.shapes import ANY, assert_shape, describe


class _Arr:
    """Minimal stand-in for a tensor/ndarray with a .shape attribute."""

    def __init__(self, shape):
        self.shape = tuple(shape)
        self.dtype = "float32"


def test_exact_shape_passes():
    assert_shape(_Arr((4, 8)), (4, 8))


def test_any_dim_wildcard():
    assert_shape(_Arr((16, 8)), (ANY, 8))
    assert_shape(_Arr((1, 8)), (ANY, 8))


def test_rank_mismatch_raises():
    with pytest.raises(AssertionError):
        assert_shape(_Arr((4, 8)), (4, 8, 2))


def test_dim_mismatch_raises():
    with pytest.raises(AssertionError):
        assert_shape(_Arr((4, 8)), (4, 16))


def test_describe_contains_shape():
    out = describe(_Arr((2, 3)))
    assert "(2, 3)" in out
