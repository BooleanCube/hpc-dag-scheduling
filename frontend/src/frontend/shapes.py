"""Pure shape-inference rules for the supported operations.

Every function here takes plain shape tuples, raises on an invalid combination, and returns
the output shape. Nothing in this module imports ``Node``, which keeps the mathematically
interesting logic unit-testable without any graph-construction ceremony.

The ``where`` keyword on each rule is a pre-rendered operand description built by
:func:`describe`; it exists purely so error messages can name the offending nodes.

Error messages follow one convention: ``"{op}: {problem}, got {actual} ({where})"``.
"""

import math
import sys
from collections.abc import Sequence

from frontend.dtypes import MAX_RANK, Shape
from frontend.exceptions import DimensionalityError, ShapeMismatchError


def _as_cost(count: int) -> float:
    """Convert an exact operation count to a float cost proxy, saturating on overflow.

    Extents are unbounded above, so a product can exceed the double range and make a plain
    ``float()`` raise ``OverflowError`` out of ``Graph.serialize``. The schema calls hints
    non-authoritative and requires that ignoring them cannot change the computed result, so
    saturating keeps the document emittable instead of failing the whole serialization over
    a scheduler estimate.

    Args:
        count: Exact integer operation count.

    Returns:
        ``float(count)``, or the largest finite float when the count exceeds it.
    """
    try:
        return float(count)
    except OverflowError:
        return sys.float_info.max


def describe(*nodes: str) -> str:
    """Render a parenthetical operand reference for an error message.

    Args:
        *nodes: Provisional or user-assigned node IDs, in operand order.

    Returns:
        For example ``"nodes 'init_0' and 'init_1'"``. A single ID yields ``"node 'x'"``,
        and three or more are comma-separated with a trailing ``"and"``.
    """
    quoted = [f"'{n}'" for n in nodes]
    if not quoted:
        return "no nodes"
    if len(quoted) == 1:
        return f"node {quoted[0]}"
    joined = ", ".join(quoted[:-1])
    return f"nodes {joined} and {quoted[-1]}"


def _infer_elementwise_binary(a: Shape, b: Shape, *, op: str, where: str) -> Shape:
    """Infer the output shape of a binary elementwise op requiring identical shapes.

    ``add``, ``multiply``, and ``divide`` share this rule exactly, differing only in the op name
    they put in the error message. They delegate here rather than each carrying a copy of the
    branch: a divergence between them would be a silent correctness bug.

    Args:
        a: Shape of the left operand.
        b: Shape of the right operand.
        op: Schema op name, used only in the error message.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The common shape.

    Raises:
        ShapeMismatchError: If the two shapes are not identical.
    """
    if a != b:
        raise ShapeMismatchError(
            f"{op}: operand shapes must match exactly, got {a} and {b} ({where})"
        )
    return a


def infer_add(a: Shape, b: Shape, *, where: str) -> Shape:
    """Infer the output shape of an elementwise sum.

    Shapes must be exactly equal, including rank. Broadcasting is deliberately unsupported:
    it would make the engine's buffer allocation and MPI decomposition depend on a rule the
    C++ side does not implement.

    Args:
        a: Shape of the left operand.
        b: Shape of the right operand.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The common shape.

    Raises:
        ShapeMismatchError: If the two shapes are not identical.
    """
    return _infer_elementwise_binary(a, b, op="add", where=where)


def infer_multiply(a: Shape, b: Shape, *, where: str) -> Shape:
    """Infer the output shape of an elementwise (Hadamard) product.

    Identical rule to :func:`infer_add`: exact shape equality, no broadcasting. This is *not* a
    contraction -- ``dot_product`` is the contraction, and the two never share an operator.

    Args:
        a: Shape of the left operand.
        b: Shape of the right operand.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The common shape.

    Raises:
        ShapeMismatchError: If the two shapes are not identical.
    """
    return _infer_elementwise_binary(a, b, op="multiply", where=where)


def infer_scale(a: Shape, *, where: str) -> Shape:
    """Infer the output shape of a scalar multiply.

    Scaling preserves shape and dtype unconditionally. This rule cannot fail for any shape
    that entered the graph through a validated node; the rank guard is defence in depth and
    gives the rank invariant a single home.

    Args:
        a: Shape of the operand.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The operand shape, unchanged.

    Raises:
        DimensionalityError: If the operand rank exceeds ``MAX_RANK``.
    """
    if len(a) > MAX_RANK:
        raise DimensionalityError(
            f"scale: operand rank must not exceed {MAX_RANK}, got rank {len(a)} ({where})"
        )
    return a


def infer_mod(a: Shape, *, where: str) -> Shape:
    """Infer the output shape of an elementwise remainder by a positive scalar.

    Shape and dtype are preserved unconditionally, exactly like :func:`infer_scale`. This rule
    cannot fail on shapes; the modulus itself is validated in ``ModNode.__init__``.

    Args:
        a: Shape of the operand.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The operand shape, unchanged.

    Raises:
        DimensionalityError: If the operand rank exceeds ``MAX_RANK``.
    """
    if len(a) > MAX_RANK:
        raise DimensionalityError(
            f"mod: operand rank must not exceed {MAX_RANK}, got rank {len(a)} ({where})"
        )
    return a


def infer_dot(a: Shape, b: Shape, *, where: str) -> Shape:
    """Infer the output shape of a contraction.

    Ranks 1 and 2 are supported in all four combinations; the contracted extent is always
    ``a[-1]`` against ``b[0]``, and the result is ``a[:-1] + b[1:]``. Vector-vector therefore
    collapses to rank 0, which schema 1.1.0 represents as an empty shape array.

    Args:
        a: Shape of the left operand.
        b: Shape of the right operand.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The contracted shape, empty for a vector-vector product.

    Raises:
        DimensionalityError: If either operand is not rank 1 or rank 2.
        ShapeMismatchError: If the contracted extents disagree.
    """
    rank_a, rank_b = len(a), len(b)
    if rank_a not in (1, 2) or rank_b not in (1, 2):
        raise DimensionalityError(
            "dot_product: operands must be rank-1 or rank-2, "
            f"got rank {rank_a} and rank {rank_b} ({where})"
        )
    if a[-1] != b[0]:
        raise ShapeMismatchError(
            f"dot_product: inner dimensions must agree, got {a} @ {b}, {a[-1]} != {b[0]} ({where})"
        )
    return a[:-1] + b[1:]


def infer_cross(a: Shape, b: Shape, *, where: str) -> Shape:
    """Infer the output shape of a 3-space cross product.

    Checks run rank-first: a user who passed a matrix wants to hear "this needs a vector",
    not "this needs length 3".

    Args:
        a: Shape of the left operand.
        b: Shape of the right operand.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        Always ``(3,)``.

    Raises:
        DimensionalityError: If either operand is not rank 1, or the vectors are not length 3.
        ShapeMismatchError: If both operands are rank 1 but of different lengths.
    """
    if len(a) != 1 or len(b) != 1:
        raise DimensionalityError(
            "cross_product: operands must be rank-1 vectors, "
            f"got rank {len(a)} and rank {len(b)} ({where})"
        )
    if a != b:
        raise ShapeMismatchError(
            f"cross_product: operand shapes must match exactly, got {a} and {b} ({where})"
        )
    if a != (3,):
        raise DimensionalityError(
            f"cross_product: only defined for length-3 vectors, got length {a[0]} ({where})"
        )
    return (3,)


def infer_divide(a: Shape, b: Shape, *, where: str) -> Shape:
    """Infer the output shape of an elementwise quotient.

    Identical rule to :func:`infer_add`: exact shape equality, no broadcasting.

    Args:
        a: Shape of the dividend.
        b: Shape of the divisor.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The common shape.

    Raises:
        ShapeMismatchError: If the two shapes are not identical.
    """
    return _infer_elementwise_binary(a, b, op="divide", where=where)


def infer_sqrt(a: Shape, *, where: str) -> Shape:
    """Infer the output shape of an elementwise square root.

    Args:
        a: Shape of the operand.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The operand shape, unchanged.

    Raises:
        DimensionalityError: If the operand rank exceeds ``MAX_RANK``.
    """
    if len(a) > MAX_RANK:
        raise DimensionalityError(
            f"sqrt: operand rank must not exceed {MAX_RANK}, got rank {len(a)} ({where})"
        )
    return a


def infer_transpose(a: Shape, *, where: str) -> Shape:
    """Infer the output shape of a matrix transpose.

    Args:
        a: Shape of the operand.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        ``(n, m)`` for an ``(m, n)`` operand.

    Raises:
        DimensionalityError: If the operand is not rank 2.
    """
    if len(a) != 2:
        raise DimensionalityError(
            f"transpose: operand must be a rank-2 matrix, got rank {len(a)} ({where})"
        )
    return (a[1], a[0])


def _require_square_matrix(a: Shape, *, op: str, where: str) -> None:
    """Check that a shape is a square matrix, rank before squareness.

    Args:
        a: Shape to check.
        op: Schema op name, used only in the error message.
        where: Operand description for the error message, from :func:`describe`.

    Raises:
        DimensionalityError: If the shape is not rank 2.
        ShapeMismatchError: If the shape is rank 2 but not square.
    """
    if len(a) != 2:
        raise DimensionalityError(
            f"{op}: matrix operand must be rank-2, got rank {len(a)} ({where})"
        )
    if a[0] != a[1]:
        raise ShapeMismatchError(f"{op}: matrix operand must be square, got {a} ({where})")


def infer_cholesky(a: Shape, *, where: str) -> Shape:
    """Infer the output shape of a Cholesky factorization.

    Args:
        a: Shape of the matrix to factor.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The operand shape, unchanged.

    Raises:
        DimensionalityError: If the operand is not rank 2.
        ShapeMismatchError: If the operand is not square.
    """
    _require_square_matrix(a, op="cholesky", where=where)
    return a


def infer_solve_triangular(a: Shape, b: Shape, *, where: str) -> Shape:
    """Infer the output shape of a triangular solve.

    Args:
        a: Shape of the lower-triangular matrix.
        b: Shape of the right-hand side, ``(n,)`` or ``(n, m)``.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The right-hand side's shape.

    Raises:
        DimensionalityError: If the matrix is not rank 2, or the right-hand side is not rank 1
            or rank 2.
        ShapeMismatchError: If the matrix is not square, or the leading extents disagree.
    """
    _require_square_matrix(a, op="solve_triangular", where=where)
    if len(b) not in (1, 2):
        raise DimensionalityError(
            f"solve_triangular: right-hand side must be rank-1 or rank-2, got rank {len(b)} "
            f"({where})"
        )
    if a[0] != b[0]:
        raise ShapeMismatchError(
            f"solve_triangular: leading extents must agree, got {a} and {b}, "
            f"{a[0]} != {b[0]} ({where})"
        )
    return b


def _require_axis(a: Shape, axis: int, *, op: str, where: str) -> None:
    """Check that an axis names a dimension of a shape.

    Negative axes are rejected rather than normalized: the serialized ``axis`` is always the
    literal one the caller wrote, and the engine needs no wrap-around rule.

    Args:
        a: Shape being indexed.
        axis: Requested axis.
        op: Schema op name, used only in the error message.
        where: Operand description for the error message, from :func:`describe`.

    Raises:
        DimensionalityError: If ``axis`` is negative or not less than the rank. No axis is valid
            for a rank-0 operand.
    """
    if not 0 <= axis < len(a):
        raise DimensionalityError(
            f"{op}: axis must be in [0, rank), got axis {axis} for rank {len(a)} ({where})"
        )


def infer_slice(a: Shape, start: int, stop: int, axis: int, *, where: str) -> Shape:
    """Infer the output shape of a contiguous half-open slice along one axis.

    Args:
        a: Shape of the operand.
        start: First index kept.
        stop: One past the last index kept.
        axis: Axis to slice.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The operand shape with ``axis`` shrunk to ``stop - start``.

    Raises:
        DimensionalityError: If ``axis`` is out of range.
        ShapeMismatchError: If the bounds are not ``0 <= start < stop <= extent``.
    """
    _require_axis(a, axis, op="slice", where=where)
    if not 0 <= start < stop <= a[axis]:
        raise ShapeMismatchError(
            f"slice: bounds must satisfy 0 <= start < stop <= {a[axis]}, "
            f"got [{start}, {stop}) on axis {axis} of {a} ({where})"
        )
    return (*a[:axis], stop - start, *a[axis + 1 :])


def infer_concat(shapes: Sequence[Shape], axis: int, *, where: str) -> Shape:
    """Infer the output shape of a concatenation along one axis.

    Args:
        shapes: Operand shapes, in order; at least one.
        axis: Axis to join along.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The common shape with ``axis`` grown to the sum of the operands' extents.

    Raises:
        DimensionalityError: If ``axis`` is out of range, or the operand ranks differ.
        ShapeMismatchError: If the operands differ anywhere except along ``axis``.
    """
    first = shapes[0]
    _require_axis(first, axis, op="concat", where=where)
    for shape in shapes[1:]:
        if len(shape) != len(first):
            raise DimensionalityError(
                f"concat: operand ranks must match, got {first} and {shape} ({where})"
            )
        if shape[:axis] != first[:axis] or shape[axis + 1 :] != first[axis + 1 :]:
            raise ShapeMismatchError(
                f"concat: operand shapes must match except along axis {axis}, "
                f"got {first} and {shape} ({where})"
            )
    return (*first[:axis], sum(shape[axis] for shape in shapes), *first[axis + 1 :])


def infer_sort(a: Shape, axis: int, *, where: str) -> Shape:
    """Infer the output shape of a sort along one axis.

    Args:
        a: Shape of the operand.
        axis: Axis to sort along.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The operand shape, unchanged.

    Raises:
        DimensionalityError: If ``axis`` is out of range, which includes every rank-0 operand.
    """
    _require_axis(a, axis, op="sort", where=where)
    return a


def infer_pct_rank(a: Shape, axis: int, *, where: str) -> Shape:
    """Infer the output shape of a percentile rank along one axis.

    Args:
        a: Shape of the operand.
        axis: Axis to rank along.
        where: Operand description for the error message, from :func:`describe`.

    Returns:
        The operand shape, unchanged.

    Raises:
        DimensionalityError: If ``axis`` is out of range, which includes every rank-0 operand.
        ShapeMismatchError: If the ranked extent is 1, since positions are divided by
            ``extent - 1``.
    """
    _require_axis(a, axis, op="pct_rank", where=where)
    if a[axis] < 2:
        raise ShapeMismatchError(
            f"pct_rank: ranked axis must have length at least 2, got length {a[axis]} "
            f"on axis {axis} of {a} ({where})"
        )
    return a


def flops_init(shape: Shape) -> float:
    """Estimate the cost of filling a source tensor: one PRNG draw per element.

    Args:
        shape: Shape of the tensor being initialized.

    Returns:
        The element count as a float, saturated at the largest finite float.
    """
    return _as_cost(math.prod(shape))


def flops_elementwise(shape: Shape) -> float:
    """Estimate the cost of an elementwise op: one operation per output element.

    Covers ``add``, ``multiply``, ``scale``, ``divide``, ``sqrt``, ``transpose``, ``slice``, and
    ``concat``. The last three do no arithmetic; counting elements moved keeps them from looking
    free.

    Args:
        shape: Output shape of the node.

    Returns:
        The element count as a float, saturated at the largest finite float.
    """
    return _as_cost(math.prod(shape))


def flops_mod(shape: Shape) -> float:
    """Estimate the cost of an elementwise remainder.

    Args:
        shape: Output shape of the node.

    Returns:
        ``2 * prod(shape)`` -- a division plus the conditional add that floored semantics need
        on top of a truncated remainder, saturated at the largest finite float.
    """
    return _as_cost(2 * math.prod(shape))


def flops_dot(a: Shape, b: Shape) -> float:
    """Estimate the cost of a contraction as two FLOPs per output element per contracted step.

    Args:
        a: Shape of the left operand.
        b: Shape of the right operand.

    Returns:
        ``2 * prod(output_shape) * contraction_dim``, which is correct for all four supported
        rank combinations including the rank-0 vector-vector result, saturated at the largest
        finite float.
    """
    output_shape = a[:-1] + b[1:]
    return _as_cost(2 * math.prod(output_shape) * a[-1])


def flops_cross() -> float:
    """Estimate the cost of a 3-space cross product.

    Returns:
        ``9.0`` -- six multiplies and three subtractions.
    """
    return 9.0


def flops_cholesky(shape: Shape) -> float:
    """Estimate the cost of factoring an ``(n, n)`` matrix.

    Args:
        shape: Shape of the matrix.

    Returns:
        ``n**3 / 3``, saturated at the largest finite float.
    """
    return _as_cost(shape[0] ** 3) / 3.0


def flops_solve_triangular(a: Shape, b: Shape) -> float:
    """Estimate the cost of a triangular solve.

    Args:
        a: Shape of the triangular matrix, ``(n, n)``.
        b: Shape of the right-hand side.

    Returns:
        ``n * prod(b)``, saturated at the largest finite float.
    """
    return _as_cost(a[0] * math.prod(b))


def flops_sort(shape: Shape, axis: int) -> float:
    """Estimate the cost of a comparison sort along one axis.

    Covers ``sort`` and ``pct_rank``.

    Args:
        shape: Shape of the operand.
        axis: Axis being sorted.

    Returns:
        ``prod(shape) * ceil(log2(shape[axis]))``, saturated at the largest finite float. Zero
        for a length-1 axis, which is already sorted.
    """
    # (n - 1).bit_length() is ceil(log2 n) exactly, with no floating-point rounding.
    return _as_cost(math.prod(shape) * (shape[axis] - 1).bit_length())
