"""Functions that combine many values into few: totals, means, order statistics.

Reductions along an axis of a matrix keep that axis with length 1. The mean of each column of a
``(100, 5)`` matrix has shape ``(1, 5)``, and :func:`expand` stretches it back to ``(100, 5)``.
"""

import math
from collections.abc import Sequence

from frontend.composites.constants import ones
from frontend.exceptions import DimensionalityError
from frontend.node import Node, composite
from frontend.primitives import require_axis, require_matrix, slice_axis, sort, sqrt


@composite
def sum_tree(parts: Sequence[Node]) -> Node:
    """Add several tensors of the same shape, in pairs, then pairs of pairs, and so on.

    Use this rather than Python's ``sum``, which makes each addition wait for the one before it.
    ``len(parts) - 1`` nodes.

    Args:
        parts: Tensors to add; at least one.

    Returns:
        The sum. A single tensor is returned as it is.

    Raises:
        ValueError: If ``parts`` is empty.
        ShapeMismatchError: If the shapes differ.
    """
    level = list(parts)
    if not level:
        raise ValueError("sum_tree: needs at least one tensor")
    while len(level) > 1:
        paired = [a + b for a, b in zip(level[::2], level[1::2], strict=False)]
        level = paired + level[2 * len(paired) :]
    return level[0]


@composite
def total(x: Node, axis: int | None = None) -> Node:
    """Add up elements. 2 nodes along an axis or for a vector, 4 for a whole matrix.

    Args:
        x: Vector or matrix.
        axis: 0 for each column, 1 for each row, or ``None`` for everything.

    Returns:
        Shape ``(1, columns)`` for axis 0, ``(rows, 1)`` for axis 1, ``()`` for everything.

    Raises:
        DimensionalityError: If ``x`` is not a vector or matrix, or has no such axis.
    """
    if len(x.shape) not in (1, 2):
        raise DimensionalityError(f"total: needs a vector or matrix, got {x!r}")
    if axis is not None:
        require_axis("total", x, axis)
    if len(x.shape) == 1:
        return x @ ones(x.shape, dtype=x.dtype)
    rows, columns = x.shape
    if axis == 0:
        return ones((1, rows), dtype=x.dtype) @ x
    if axis == 1:
        return x @ ones((columns, 1), dtype=x.dtype)
    return ones(rows, dtype=x.dtype) @ (x @ ones(columns, dtype=x.dtype))


@composite
def mean(x: Node, axis: int | None = None) -> Node:
    """Average elements. 1 node more than :func:`total`.

    Args:
        x: Vector or matrix.
        axis: As for :func:`total`.

    Returns:
        The averages, shaped as by :func:`total`.

    Raises:
        DimensionalityError: If ``x`` is not a vector or matrix, or has no such axis.
    """
    summed = total(x, axis)
    return summed / (math.prod(x.shape) if axis is None else x.shape[axis])


@composite
def expand(x: Node, length: int, axis: int) -> Node:
    """Repeat the only row or column of a matrix. 2 nodes.

    Shapes never stretch by themselves, so this is how a mean is subtracted from its column::

        x - expand(mean(x, axis=0), x.shape[0], axis=0)

    Args:
        x: Matrix whose extent along ``axis`` is 1.
        length: New extent.
        axis: 0 to repeat a row downwards, 1 to repeat a column sideways.

    Returns:
        The repeated matrix.

    Raises:
        DimensionalityError: If ``x`` is not a matrix or has more than one row or column to repeat.
    """
    require_matrix("expand", x)
    require_axis("expand", x, axis)
    if x.shape[axis] != 1:
        raise DimensionalityError(f"expand: axis {axis} must have length 1, got {x!r}")
    if axis == 0:
        return ones((length, 1), dtype=x.dtype) @ x
    return x @ ones((1, length), dtype=x.dtype)


@composite
def center(x: Node, axis: int) -> Node:
    """Subtract the mean along an axis. 7 nodes.

    Args:
        x: Matrix.
        axis: 0 to center each column, 1 to center each row.

    Returns:
        A matrix of the same shape.

    Raises:
        DimensionalityError: If ``x`` is not a matrix.
    """
    require_matrix("center", x)
    require_axis("center", x, axis)
    return x - expand(mean(x, axis), x.shape[axis], axis)


@composite
def variance(x: Node, axis: int) -> Node:
    """Take the population variance, dividing by the count as ``numpy.var`` does. 11 nodes.

    Args:
        x: Matrix.
        axis: 0 for each column, 1 for each row.

    Returns:
        The variances, shaped as by :func:`total`.

    Raises:
        DimensionalityError: If ``x`` is not a matrix.
    """
    return mean(center(x, axis) ** 2, axis)


@composite
def std(x: Node, axis: int) -> Node:
    """Take the population standard deviation. 12 nodes.

    Args:
        x: Matrix.
        axis: 0 for each column, 1 for each row.

    Returns:
        The standard deviations, shaped as by :func:`total`.

    Raises:
        DimensionalityError: If ``x`` is not a matrix.
    """
    return sqrt(variance(x, axis))


@composite
def largest(x: Node, axis: int = 0) -> Node:
    """Find the largest element along an axis. 2 nodes.

    Args:
        x: Vector or tensor.
        axis: Axis to search.

    Returns:
        A tensor whose extent along ``axis`` is 1.

    Raises:
        DimensionalityError: If the axis does not exist.
    """
    ordered = sort(x, axis)
    return slice_axis(ordered, x.shape[axis] - 1, x.shape[axis], axis)


@composite
def smallest(x: Node, axis: int = 0) -> Node:
    """Find the smallest element along an axis. 2 nodes.

    Args:
        x: Vector or tensor.
        axis: Axis to search.

    Returns:
        A tensor whose extent along ``axis`` is 1.

    Raises:
        DimensionalityError: If the axis does not exist.
    """
    return slice_axis(sort(x, axis), 0, 1, axis)


@composite
def quantile(x: Node, q: float, axis: int = 0, *, is_sorted: bool = False) -> Node:
    """Take a quantile, interpolating as ``numpy.quantile`` does. 6 nodes.

    Args:
        x: Vector or tensor.
        q: Between 0 and 1; 0.5 is the median.
        axis: Axis to work along.
        is_sorted: Skip the sort because ``x`` is already ascending, which saves a node. Several
            quantiles of the same data can then share one sort.

    Returns:
        A tensor whose extent along ``axis`` is 1.

    Raises:
        ValueError: If ``q`` is not between 0 and 1.
        DimensionalityError: If the axis does not exist.
    """
    if not 0 <= q <= 1:
        raise ValueError(f"quantile: q must be between 0 and 1, got {q!r}")
    ordered = x if is_sorted else sort(x, axis)
    if axis not in range(len(x.shape)):
        raise DimensionalityError(f"quantile: axis {axis} does not exist, got {x!r}")
    last = x.shape[axis] - 1
    below = math.floor(q * last)
    above = min(below + 1, last)
    weight = q * last - below
    return (
        slice_axis(ordered, below, below + 1, axis) * (1 - weight)
        + slice_axis(ordered, above, above + 1, axis) * weight
    )


@composite
def median(x: Node, axis: int = 0) -> Node:
    """Take the median. 6 nodes.

    Args:
        x: Vector or tensor.
        axis: Axis to work along.

    Returns:
        A tensor whose extent along ``axis`` is 1.

    Raises:
        DimensionalityError: If the axis does not exist.
    """
    return quantile(x, 0.5, axis)
