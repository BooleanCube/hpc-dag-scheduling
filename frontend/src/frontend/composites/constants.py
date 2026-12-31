"""Tensors with fixed values. They take no seed, because nothing in them is random."""

from collections.abc import Sequence

from frontend.dtypes import DType
from frontend.node import Node, composite
from frontend.primitives import init


def zeros(shape: int | Sequence[int], *, dtype: DType = "float64") -> Node:
    """Create a tensor of zeros. 1 node.

    Args:
        shape: As for :func:`~frontend.primitives.init`.
        dtype: Element type.

    Returns:
        The tensor.
    """
    return init(shape, seed=0, distribution="zeros", dtype=dtype)


def ones(shape: int | Sequence[int], *, dtype: DType = "float64") -> Node:
    """Create a tensor of ones. 1 node.

    Args:
        shape: As for :func:`~frontend.primitives.init`.
        dtype: Element type.

    Returns:
        The tensor.
    """
    return init(shape, seed=0, distribution="ones", dtype=dtype)


def eye(size: int, *, dtype: DType = "float64") -> Node:
    """Create an identity matrix. 1 node.

    Args:
        size: Number of rows and columns.
        dtype: Element type.

    Returns:
        A ``(size, size)`` matrix.
    """
    return init((size, size), seed=0, distribution="eye", dtype=dtype)


@composite
def constant(value: float, shape: int | Sequence[int] = (), *, dtype: DType = "float64") -> Node:
    """Create a tensor holding one value everywhere. 2 nodes.

    Args:
        value: The value.
        shape: As for :func:`~frontend.primitives.init`. A scalar by default.
        dtype: Element type.

    Returns:
        The tensor.
    """
    return ones(shape, dtype=dtype) * value
