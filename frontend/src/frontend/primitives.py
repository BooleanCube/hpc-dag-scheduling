"""The 16 primitive operations. Each function creates exactly one node.

These are the only operations the C++ engine implements. Everything in :mod:`frontend.composites`
is built from them. Every function checks its operands at once, so a mistake raises on the line
that made it.

Error messages have the form ``operation: problem, got what was passed``.
"""

import math
import struct
from collections.abc import Sequence

from frontend.dtypes import DISTRIBUTIONS, DTYPES, Distribution, DType, OpName, Shape, promote
from frontend.exceptions import DimensionalityError, ShapeMismatchError, UninitializedNodeError
from frontend.node import Node, is_integer, is_number

MAX_RANK = 8
"""Most dimensions a tensor can have."""

MAX_EXTENT = 2**63 - 1
"""Largest extent: what the engine's 64-bit integers can hold."""

MAX_SEED = 2**64 - 1
"""Largest seed."""


def _as_stored(op: str, setting: str, value: float, dtype: DType) -> float:
    """Return a number as the engine will use it, rounded to the operand's dtype.

    Args:
        op: Operation name, for the message.
        setting: What the number is, for the message.
        value: The number.
        dtype: Element type of the operand.

    Returns:
        The rounded number.

    Raises:
        TypeError: If ``value`` is not a number.
        ValueError: If it is NaN, infinite, or too large for the dtype.
    """
    if not is_number(value):
        raise TypeError(f"{op}: {setting} must be a number, got {value!r}")
    try:
        code = "f" if dtype == "float32" else "d"
        stored: float = struct.unpack(code, struct.pack(code, value))[0]
    except (OverflowError, struct.error):
        stored = math.inf
    if not math.isfinite(stored):
        raise ValueError(f"{op}: {setting} must be finite in {dtype}, got {value!r}")
    return stored


def require_nodes(op: str, *operands: Node) -> None:
    """Check that every operand is a node.

    Args:
        op: Operation name, for the message.
        *operands: Values to check.

    Raises:
        TypeError: If one is not a :class:`~frontend.node.Node`.
    """
    for operand in operands:
        if not isinstance(operand, Node):
            raise TypeError(f"{op}: operands must be nodes, got {type(operand).__name__}")


def require_matrix(op: str, matrix: Node, *, square: bool = False) -> None:
    """Check that a node is a matrix.

    Args:
        op: Operation name, for the message.
        matrix: Node to check.
        square: Whether it must also be square.

    Raises:
        DimensionalityError: If it is not a matrix.
        ShapeMismatchError: If it must be square and is not.
    """
    if len(matrix.shape) != 2:
        raise DimensionalityError(f"{op}: needs a matrix, got {matrix!r}")
    if square and matrix.shape[0] != matrix.shape[1]:
        raise ShapeMismatchError(f"{op}: needs a square matrix, got {matrix!r}")


def require_axis(op: str, x: Node, axis: int) -> None:
    """Check that an axis exists.

    Args:
        op: Operation name, for the message.
        x: Operand.
        axis: Axis to check.

    Raises:
        TypeError: If ``axis`` is not an integer.
        DimensionalityError: If ``x`` has no such axis. Negative axes are not supported.
    """
    if not is_integer(axis):
        raise TypeError(f"{op}: axis must be an integer, got {axis!r}")
    if not 0 <= axis < len(x.shape):
        raise DimensionalityError(f"{op}: axis {axis} does not exist, got {x!r}")


def _is_input(x: Node, *distributions: Distribution) -> bool:
    """Return whether a node is an ``init`` with one of the given distributions.

    Args:
        x: Node to check.
        *distributions: Distributions to look for.

    Returns:
        ``True`` if it is.
    """
    return x.op == "init" and x.fields["distribution"] in distributions


# ------------------------------------------------------------------------------------------------
# Input
# ------------------------------------------------------------------------------------------------


def init(
    shape: int | Sequence[int] | None = None,
    *,
    seed: int | None = None,
    distribution: Distribution = "uniform",
    dtype: DType = "float64",
    name: str | None = None,
) -> Node:
    """Create a scalar, vector or matrix whose values the engine generates from a seed.

    Only the shape and the seed travel to the cluster, never the values. The same seed, shape and
    distribution always give the same values, so different inputs need different seeds.

    Args:
        shape: ``()`` for a scalar, ``n`` or ``(n,)`` for a vector, ``(rows, columns)`` for a
            matrix. Up to 8 dimensions.
        seed: Integer from 0 to ``2**64 - 1``.
        distribution: ``"uniform"`` on ``[0, 1)``, ``"normal"`` with mean 0 and variance 1,
            ``"zeros"``, ``"ones"``, or ``"eye"``, the identity matrix.
        dtype: ``"float64"`` or ``"float32"``.
        name: Optional node ID, as in :meth:`~frontend.node.Node.named`.

    Returns:
        An ``init`` node.

    Raises:
        UninitializedNodeError: If the shape or seed is missing or invalid.
        ValueError: If the distribution, dtype or name is not legal.
    """
    if shape is None:
        raise UninitializedNodeError("init: a shape is required")
    extents = tuple(shape) if isinstance(shape, Sequence) else (shape,)
    if len(extents) > MAX_RANK:
        raise UninitializedNodeError(f"init: at most {MAX_RANK} dimensions, got {extents}")
    if not all(is_integer(extent) and 1 <= extent <= MAX_EXTENT for extent in extents):
        raise UninitializedNodeError(
            f"init: extents must be integers from 1 to 2**63 - 1, got {extents}"
        )
    if seed is None:
        raise UninitializedNodeError("init: a seed is required")
    if not is_integer(seed) or not 0 <= seed <= MAX_SEED:
        raise UninitializedNodeError(f"init: seed must be an integer in [0, 2**64), got {seed!r}")
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"init: distribution must be one of {DISTRIBUTIONS}, got {distribution!r}")
    if dtype not in DTYPES:
        raise ValueError(f"init: dtype must be one of {DTYPES}, got {dtype!r}")
    if distribution == "eye" and (len(extents) != 2 or extents[0] != extents[1]):
        raise UninitializedNodeError(f"init: 'eye' needs a square matrix shape, got {extents}")
    fields = {"seed": seed, "shape": list(extents), "distribution": distribution}
    node = Node("init", (), extents, dtype, fields=fields, est_flops=float(math.prod(extents)))
    return node if name is None else node.named(name)


# ------------------------------------------------------------------------------------------------
# Elementwise
# ------------------------------------------------------------------------------------------------


def _elementwise(op: OpName, left: Node, right: Node) -> Node:
    """Build an elementwise operation on two tensors of the same shape.

    Args:
        op: Operation name.
        left: First operand.
        right: Second operand.

    Returns:
        The node.

    Raises:
        TypeError: If an operand is not a node.
        ShapeMismatchError: If the shapes differ.
    """
    require_nodes(op, left, right)
    if left.shape != right.shape:
        raise ShapeMismatchError(f"{op}: shapes must match exactly, got {left!r} and {right!r}")
    dtype = promote(left.dtype, right.dtype)
    return Node(op, (left, right), left.shape, dtype, est_flops=float(math.prod(left.shape)))


def add(left: Node, right: Node) -> Node:
    """Add two tensors elementwise. Usually written ``left + right``.

    Args:
        left: First operand.
        right: Second operand, of the same shape.

    Returns:
        An ``add`` node.

    Raises:
        ShapeMismatchError: If the shapes differ.
    """
    return _elementwise("add", left, right)


def multiply(left: Node, right: Node) -> Node:
    """Multiply two tensors elementwise. Usually written ``left * right``.

    Args:
        left: First operand.
        right: Second operand, of the same shape.

    Returns:
        A ``multiply`` node.

    Raises:
        ShapeMismatchError: If the shapes differ.
    """
    return _elementwise("multiply", left, right)


def divide(left: Node, right: Node) -> Node:
    """Divide two tensors elementwise. Usually written ``left / right``.

    A zero in the divisor's data is found by the engine at run time.

    Args:
        left: Dividend.
        right: Divisor, of the same shape.

    Returns:
        A ``divide`` node.

    Raises:
        ShapeMismatchError: If the shapes differ.
        ZeroDivisionError: If the divisor is a ``zeros`` input.
    """
    node = _elementwise("divide", left, right)
    if _is_input(right, "zeros"):
        raise ZeroDivisionError(f"divide: the divisor is all zeros, got {right!r}")
    return node


def scale(x: Node, factor: float) -> Node:
    """Multiply every element by a number. Usually written ``x * factor``.

    Args:
        x: Operand.
        factor: Number that is finite in the dtype of ``x``.

    Returns:
        A ``scale`` node. The dtype of ``x`` is kept.

    Raises:
        TypeError: If ``factor`` is not a number.
        ValueError: If ``factor`` is NaN, infinite or too large for the dtype.
    """
    require_nodes("scale", x)
    _as_stored("scale", "factor", factor, x.dtype)
    fields = {"factor": float(factor)}
    return Node("scale", (x,), x.shape, x.dtype, fields=fields, est_flops=float(math.prod(x.shape)))


def mod(x: Node, modulus: float) -> Node:
    """Take the remainder of every element by a number. Usually written ``x % modulus``.

    Args:
        x: Operand.
        modulus: Number that is positive and finite in the dtype of ``x``.

    Returns:
        A ``mod`` node with values in ``[0, modulus)``, as in Python and NumPy. Rounding can turn a
        tiny negative element into ``modulus`` itself.

    Raises:
        TypeError: If ``modulus`` is not a number.
        ValueError: If ``modulus`` is not positive and finite.
    """
    require_nodes("mod", x)
    if not _as_stored("mod", "modulus", modulus, x.dtype) > 0:
        raise ValueError(f"mod: modulus must be positive in {x.dtype}, got {modulus!r}")
    fields = {"modulus": float(modulus)}
    # Two operations per element: a division, then a correction to make the result non-negative.
    cost = float(2 * math.prod(x.shape))
    return Node("mod", (x,), x.shape, x.dtype, fields=fields, est_flops=cost)


def sqrt(x: Node) -> Node:
    """Take the square root of every element.

    A negative element is found by the engine at run time.

    Args:
        x: Operand.

    Returns:
        A ``sqrt`` node.
    """
    require_nodes("sqrt", x)
    return Node("sqrt", (x,), x.shape, x.dtype, est_flops=float(math.prod(x.shape)))


# ------------------------------------------------------------------------------------------------
# Linear algebra
# ------------------------------------------------------------------------------------------------


def dot_product(left: Node, right: Node) -> Node:
    """Multiply matrices or vectors. Usually written ``left @ right``.

    Args:
        left: Vector or matrix.
        right: Vector or matrix whose first extent equals the last extent of ``left``.

    Returns:
        A ``dot_product`` node. Two vectors give a scalar of shape ``()``.

    Raises:
        DimensionalityError: If an operand is not a vector or matrix.
        ShapeMismatchError: If the inner extents differ.
    """
    require_nodes("dot_product", left, right)
    if len(left.shape) not in (1, 2) or len(right.shape) not in (1, 2):
        raise DimensionalityError(
            f"dot_product: needs vectors or matrices, got {left!r} and {right!r}"
        )
    if left.shape[-1] != right.shape[0]:
        raise ShapeMismatchError(
            f"dot_product: inner extents {left.shape[-1]} and {right.shape[0]} differ, "
            f"got {left!r} and {right!r}"
        )
    shape: Shape = left.shape[:-1] + right.shape[1:]
    cost = float(2 * math.prod(shape) * right.shape[0])
    dtype = promote(left.dtype, right.dtype)
    return Node("dot_product", (left, right), shape, dtype, est_flops=cost)


def cross_product(left: Node, right: Node) -> Node:
    """Take the cross product of two vectors of length 3.

    Args:
        left: First vector.
        right: Second vector.

    Returns:
        A ``cross_product`` node of shape ``(3,)``.

    Raises:
        DimensionalityError: If an operand is not a vector of length 3.
        ShapeMismatchError: If both are vectors but their lengths differ.
    """
    require_nodes("cross_product", left, right)
    if len(left.shape) == len(right.shape) == 1 and left.shape != right.shape:
        raise ShapeMismatchError(f"cross_product: lengths differ, got {left!r} and {right!r}")
    if left.shape != (3,) or right.shape != (3,):
        raise DimensionalityError(
            f"cross_product: needs vectors of length 3, got {left!r} and {right!r}"
        )
    dtype = promote(left.dtype, right.dtype)
    return Node("cross_product", (left, right), (3,), dtype, est_flops=9.0)


def transpose(matrix: Node) -> Node:
    """Swap the rows and columns of a matrix. Usually written ``matrix.T``.

    Args:
        matrix: Matrix.

    Returns:
        A ``transpose`` node.

    Raises:
        DimensionalityError: If the operand is not a matrix.
    """
    require_nodes("transpose", matrix)
    require_matrix("transpose", matrix)
    rows, columns = matrix.shape
    cost = float(rows * columns)
    return Node("transpose", (matrix,), (columns, rows), matrix.dtype, est_flops=cost)


def cholesky(matrix: Node) -> Node:
    """Factor a symmetric positive-definite matrix ``A`` as ``L @ L.T``.

    Whether the data is positive-definite is found by the engine at run time. ``X.T @ X`` may not
    be, so add a multiple of :func:`~frontend.composites.constants.eye` to it first.

    Args:
        matrix: Square matrix. Only its lower triangle is read.

    Returns:
        A ``cholesky`` node holding the lower-triangular ``L``.

    Raises:
        DimensionalityError: If the operand is not a matrix.
        ShapeMismatchError: If it is not square.
        ValueError: If it is an ``init`` other than ``eye``, which is not positive-definite.
    """
    require_nodes("cholesky", matrix)
    require_matrix("cholesky", matrix, square=True)
    unusable: tuple[Distribution, ...] = ("zeros",)
    if matrix.shape[0] > 1:
        unusable = ("uniform", "normal", "zeros", "ones")
    if _is_input(matrix, *unusable):
        raise ValueError(
            f"cholesky: a {matrix.fields['distribution']!r} input is not positive-definite; "
            f"factor x.T @ x plus a multiple of eye instead, got {matrix!r}"
        )
    cost = matrix.shape[0] ** 3 / 3
    return Node("cholesky", (matrix,), matrix.shape, matrix.dtype, est_flops=cost)


def solve_triangular(lower: Node, rhs: Node, *, transpose: bool = False) -> Node:
    """Solve ``lower @ x = rhs`` for ``x``, where ``lower`` is lower-triangular.

    Args:
        lower: Square matrix. Only its lower triangle is read.
        rhs: Vector or matrix with as many rows as ``lower``.
        transpose: Solve ``lower.T @ x = rhs`` instead.

    Returns:
        A ``solve_triangular`` node shaped like ``rhs``.

    Raises:
        TypeError: If ``transpose`` is not a ``bool``.
        DimensionalityError: If ``lower`` is not a matrix, or ``rhs`` not a vector or matrix.
        ShapeMismatchError: If ``lower`` is not square, or the row counts differ.
        ZeroDivisionError: If ``lower`` is a ``zeros`` input.
    """
    require_nodes("solve_triangular", lower, rhs)
    if not isinstance(transpose, bool):
        raise TypeError(f"solve_triangular: transpose must be a bool, got {transpose!r}")
    require_matrix("solve_triangular", lower, square=True)
    if len(rhs.shape) not in (1, 2):
        raise DimensionalityError(
            f"solve_triangular: right-hand side must be a vector or matrix, got {rhs!r}"
        )
    if lower.shape[0] != rhs.shape[0]:
        raise ShapeMismatchError(f"solve_triangular: row counts differ, got {lower!r} and {rhs!r}")
    if _is_input(lower, "zeros"):
        raise ZeroDivisionError(f"solve_triangular: the diagonal is all zeros, got {lower!r}")
    return Node(
        "solve_triangular",
        (lower, rhs),
        rhs.shape,
        promote(lower.dtype, rhs.dtype),
        fields={"transpose": transpose},
        est_flops=float(lower.shape[0] * math.prod(rhs.shape)),
    )


# ------------------------------------------------------------------------------------------------
# Layout and ordering
# ------------------------------------------------------------------------------------------------


def slice_axis(x: Node, start: int, stop: int, axis: int = 0) -> Node:
    """Select the range ``[start, stop)`` along one axis. Usually written ``x[start:stop]``.

    Args:
        x: Operand.
        start: First index kept.
        stop: One past the last index kept.
        axis: Axis to select along.

    Returns:
        A ``slice`` node.

    Raises:
        TypeError: If a bound or the axis is not an integer.
        DimensionalityError: If the axis does not exist.
        ShapeMismatchError: If the range is empty or reaches outside the tensor.
    """
    require_nodes("slice", x)
    require_axis("slice", x, axis)
    if not is_integer(start) or not is_integer(stop):
        raise TypeError(f"slice: bounds must be integers, got {start!r} and {stop!r}")
    if not 0 <= start < stop <= x.shape[axis]:
        raise ShapeMismatchError(
            f"slice: range [{start}, {stop}) does not fit axis {axis}, got {x!r}"
        )
    shape = (*x.shape[:axis], stop - start, *x.shape[axis + 1 :])
    fields = {"axis": axis, "start": start, "stop": stop}
    cost = float(math.prod(shape))
    return Node("slice", (x,), shape, x.dtype, fields=fields, est_flops=cost)


def concat(parts: Sequence[Node], axis: int = 0) -> Node:
    """Join two or more tensors along one axis.

    Args:
        parts: Tensors whose shapes match except along ``axis``.
        axis: Axis to join along.

    Returns:
        A ``concat`` node.

    Raises:
        ValueError: If there are fewer than 2 parts.
        DimensionalityError: If the axis does not exist or the numbers of dimensions differ.
        ShapeMismatchError: If the shapes differ other than along ``axis``.
    """
    parts = tuple(parts)
    require_nodes("concat", *parts)
    if len(parts) < 2:
        raise ValueError(f"concat: needs at least 2 parts, got {len(parts)}")
    first = parts[0]
    require_axis("concat", first, axis)
    for part in parts[1:]:
        if len(part.shape) != len(first.shape):
            raise DimensionalityError(
                f"concat: numbers of dimensions differ, got {first!r} and {part!r}"
            )
        if any(
            a != b
            for i, (a, b) in enumerate(zip(first.shape, part.shape, strict=True))
            if i != axis
        ):
            raise ShapeMismatchError(
                f"concat: shapes must match except along axis {axis}, got {first!r} and {part!r}"
            )
    joined = sum(part.shape[axis] for part in parts)
    shape = (*first.shape[:axis], joined, *first.shape[axis + 1 :])
    dtype = promote(*(part.dtype for part in parts))
    cost = float(math.prod(shape))
    return Node("concat", parts, shape, dtype, fields={"axis": axis}, est_flops=cost)


def _sort_flops(x: Node, axis: int) -> float:
    """Estimate the comparisons needed to sort along one axis.

    Args:
        x: Operand.
        axis: Sorted axis.

    Returns:
        The element count times ``ceil(log2(length))``.
    """
    return float(math.prod(x.shape) * (x.shape[axis] - 1).bit_length())


def sort(x: Node, axis: int = 0) -> Node:
    """Sort in ascending order along one axis.

    Args:
        x: Operand.
        axis: Axis to sort along.

    Returns:
        A ``sort`` node.

    Raises:
        DimensionalityError: If the axis does not exist.
    """
    require_nodes("sort", x)
    require_axis("sort", x, axis)
    cost = _sort_flops(x, axis)
    return Node("sort", (x,), x.shape, x.dtype, fields={"axis": axis}, est_flops=cost)


def pct_rank(x: Node, axis: int = 1) -> Node:
    """Replace every element by its rank along one axis, scaled to ``[0, 1]``.

    The smallest element gets 0 and the largest gets 1. Equal elements share the average of their
    ranks, so ``[1, 5, 5]`` becomes ``[0, 0.75, 0.75]``.

    Args:
        x: Operand.
        axis: Axis to rank along. The default ranks across assets on each date of a panel.

    Returns:
        A ``pct_rank`` node.

    Raises:
        DimensionalityError: If the axis does not exist.
        ShapeMismatchError: If the axis has length 1.
    """
    require_nodes("pct_rank", x)
    require_axis("pct_rank", x, axis)
    if x.shape[axis] < 2:
        raise ShapeMismatchError(f"pct_rank: axis {axis} needs length 2 or more, got {x!r}")
    cost = _sort_flops(x, axis)
    return Node("pct_rank", (x,), x.shape, x.dtype, fields={"axis": axis}, est_flops=cost)
