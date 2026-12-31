"""Composites for quantitative research: rolling statistics, correlations, and SPD solves.

Everything here follows the rules of :mod:`frontend.math`. Each function is a plain Python function
that emits primitives only, labels every node it emits, documents its exact node count, and shares
nothing with other calls: ``rolling_mean(x, 5) + rolling_var(x, 5)`` builds the window sums twice.

A *panel* is a time-by-asset matrix, so axis 0 is time. Rolling functions work down axis 0 and drop
the incomplete windows at the start: ``T`` rows in, ``T - window + 1`` rows out, where output row
``t`` covers input rows ``t`` to ``t + window - 1``.

**Division is guarded, not checked.** A constant series has zero variance, and whether a series is
constant depends on the data, so the correlations add a small ``eps`` under the square root. The
guard also has to absorb rounding, which can push a zero variance slightly negative: raise ``eps``
for inputs much larger than 1.
"""

import math as _math

from frontend.exceptions import DimensionalityError, ShapeMismatchError
from frontend.math import _ones_like, sum_tree
from frontend.node import Node
from frontend.ops.arithmetic import AddNode, DivideNode, MultiplyNode, ScaleNode, SqrtNode
from frontend.ops.init_op import InitNode
from frontend.ops.linalg import CholeskyNode, SolveTriangularNode, TransposeNode
from frontend.ops.ordering import SortNode
from frontend.ops.products import DotProductNode
from frontend.ops.structural import SliceNode

__all__ = [
    "corr",
    "delta",
    "gram",
    "quantile",
    "rolling_corr",
    "rolling_mean",
    "rolling_sum",
    "rolling_var",
    "solve_spd",
]


def _validate_count(what: str, value: int) -> None:
    """Check that a window or lag is a positive integer.

    Args:
        what: Parameter name, for the error message.
        value: Value to check.

    Raises:
        ValueError: If ``value`` is a ``bool``, is not an ``int``, or is less than 1.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{what} must be an int >= 1, got {value!r}")


def _validate_eps(eps: float) -> None:
    """Check that a denominator guard is a positive finite number.

    Args:
        eps: Value to check.

    Raises:
        ValueError: If ``eps`` is not strictly positive and finite.
    """
    if not (_math.isfinite(eps) and eps > 0):
        raise ValueError(f"eps must be positive and finite, got {eps!r}")


def _require_rows(x: Node, needed: int, *, op: str) -> int:
    """Check that a node has enough rows along axis 0.

    Args:
        x: Node to check.
        needed: Fewest rows that leave a non-empty result.
        op: Composite name, for the error message.

    Returns:
        The number of rows.

    Raises:
        DimensionalityError: If ``x`` is rank 0.
        ShapeMismatchError: If ``x`` has fewer than ``needed`` rows.
    """
    shape = x.output_shape
    if not shape:
        raise DimensionalityError(
            f"{op}: operand must have rank 1 or higher, got rank 0 (node '{x.display_id}')"
        )
    if shape[0] < needed:
        raise ShapeMismatchError(
            f"{op}: needs at least {needed} rows, got {shape} (node '{x.display_id}')"
        )
    return shape[0]


def _subtract(left: Node, right: Node, *, label: str) -> Node:
    """Build a labelled difference. Emits 2 nodes, exactly as ``left - right`` does.

    Args:
        left: Left operand.
        right: Right operand.
        label: Label for the ``add``; the negation appends a suffix.

    Returns:
        The node holding ``left - right``.
    """
    return AddNode(left, ScaleNode(right, -1.0, label=f"{label}/neg"), label=label)


def _correlation(
    count: int,
    sums: tuple[Node, Node, Node, Node, Node],
    *,
    eps: float,
    prefix: str,
) -> Node:
    """Turn five sums into a correlation. Emits 18 nodes.

    Args:
        count: Number of observations ``w`` behind each sum.
        sums: ``(Sx, Sy, Sxx, Syy, Sxy)``, all of one shape.
        eps: Guard added under the square root.
        prefix: Label prefix for every emitted node.

    Returns:
        ``(w*Sxy - Sx*Sy) / sqrt((w*Sxx - Sx**2) * (w*Syy - Sy**2) + eps)``.
    """
    sx, sy, sxx, syy, sxy = sums

    def centred(product: Node, left: Node, right: Node, part: str) -> Node:
        """Build ``w * product - left * right``. Emits 4 nodes.

        Args:
            product: Sum of products.
            left: Sum of the first series.
            right: Sum of the second series.
            part: Label suffix naming the quantity.

        Returns:
            The centred sum of products, scaled by ``w**2``.
        """
        scaled = ScaleNode(product, float(count), label=f"{prefix}/{part}_scaled")
        cross = MultiplyNode(left, right, label=f"{prefix}/{part}_means")
        return _subtract(scaled, cross, label=f"{prefix}/{part}")

    covariance = centred(sxy, sx, sy, "cov")
    variances = MultiplyNode(
        centred(sxx, sx, sx, "varx"), centred(syy, sy, sy, "vary"), label=f"{prefix}/varprod"
    )
    guard = ScaleNode(_ones_like(variances, label=f"{prefix}/ones"), eps, label=f"{prefix}/eps")
    guarded = AddNode(variances, guard, label=f"{prefix}/guarded")
    return DivideNode(covariance, SqrtNode(guarded, label=f"{prefix}/std"), label=f"{prefix}/corr")


def gram(x: Node, *, label_prefix: str = "gram") -> Node:
    """Build the Gram matrix ``x.T @ x``. Emits 2 nodes.

    The result is only guaranteed positive *semi*definite. Add a multiple of an ``eye`` input
    before factoring it.

    Args:
        x: Rank-2 operand of shape ``(m, n)``.
        label_prefix: Prefix for the ``label`` of every emitted node.

    Returns:
        An ``(n, n)`` node.

    Raises:
        DimensionalityError: If ``x`` is not rank 2.
    """
    return DotProductNode(TransposeNode(x, label=f"{label_prefix}/t"), x, label=label_prefix)


def solve_spd(a: Node, b: Node, *, label_prefix: str = "solve_spd") -> Node:
    """Solve ``a x = b`` for a symmetric positive-definite ``a``. Emits 3 nodes.

    Factors ``a = L L.T``, then solves ``L z = b`` and ``L.T x = z``.

    Args:
        a: Square symmetric positive-definite matrix.
        b: Right-hand side, a vector or a matrix of columns.
        label_prefix: Prefix for the ``label`` of every emitted node.

    Returns:
        A node shaped like ``b``.

    Raises:
        DimensionalityError: If ``a`` is not rank 2, or ``b`` is not rank 1 or 2.
        ShapeMismatchError: If ``a`` is not square, or the leading extents disagree.
        ValueError: If ``a`` is a raw input that is not positive-definite.
    """
    lower = CholeskyNode(a, label=f"{label_prefix}/chol")
    forward = SolveTriangularNode(lower, b, label=f"{label_prefix}/forward")
    return SolveTriangularNode(lower, forward, True, label=f"{label_prefix}/backward")


def rolling_sum(x: Node, window: int, *, label_prefix: str = "rolling_sum") -> Node:
    """Sum every full window of consecutive rows, by doubling.

    Sums over windows of 1, 2, 4, 8, ... come from adding a window to a shifted copy of itself.
    The pieces matching the binary digits of ``window`` are then sliced to their offsets and added.
    Emits ``3 * floor(log2 window) + 2 * popcount(window) - 1`` nodes: 3 per doubling, a slice per
    piece, and an add between pieces. ``window == 1`` still emits its one slice, so the count
    depends on the parameter alone.

    A running sum would need one node per row, in a chain, and would accumulate rounding error along
    it. Here every output adds at most ``window`` terms.

    Args:
        x: Operand of rank 1 or higher; axis 0 is time.
        window: Rows per window, at least 1.
        label_prefix: Prefix for the ``label`` of every emitted node.

    Returns:
        A node with ``T - window + 1`` rows.

    Raises:
        ValueError: If ``window`` is not an int >= 1.
        DimensionalityError: If ``x`` is rank 0.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    _validate_count("window", window)
    rows = _require_rows(x, window, op="rolling_sum")
    out_rows = rows - window + 1

    doubled = [x]  # doubled[k] holds the sums over windows of 2**k rows
    for level in range(1, window.bit_length()):
        half = 2 ** (level - 1)
        previous = doubled[-1]
        length = previous.output_shape[0]
        doubled.append(
            AddNode(
                SliceNode(previous, 0, length - half, label=f"{label_prefix}/head{2 * half}"),
                SliceNode(previous, half, length, label=f"{label_prefix}/tail{2 * half}"),
                label=f"{label_prefix}/win{2 * half}",
            )
        )

    pieces: list[Node] = []
    offset = 0
    for level in reversed(range(window.bit_length())):
        if window >> level & 1:
            pieces.append(
                SliceNode(
                    doubled[level],
                    offset,
                    offset + out_rows,
                    label=f"{label_prefix}/piece{2**level}",
                )
            )
            offset += 2**level
    return sum_tree(pieces, prefix=label_prefix)


def rolling_mean(x: Node, window: int, *, label_prefix: str = "rolling_mean") -> Node:
    """Average every full window of consecutive rows.

    Emits ``R + 1`` nodes, where ``R`` is the node count of :func:`rolling_sum`.

    Args:
        x: Operand of rank 1 or higher; axis 0 is time.
        window: Rows per window, at least 1.
        label_prefix: Prefix for the ``label`` of every emitted node.

    Returns:
        A node with ``T - window + 1`` rows.

    Raises:
        ValueError: If ``window`` is not an int >= 1.
        DimensionalityError: If ``x`` is rank 0.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    total = rolling_sum(x, window, label_prefix=f"{label_prefix}/sum")
    return ScaleNode(total, 1.0 / window, label=label_prefix)


def rolling_var(x: Node, window: int, *, label_prefix: str = "rolling_var") -> Node:
    """Take the population variance of every full window of consecutive rows.

    Computes ``mean(x**2) - mean(x)**2``, dividing by ``window`` rather than ``window - 1``, as
    ``numpy.var`` does by default. Emits ``2 * R + 6`` nodes, where ``R`` is the node count of
    :func:`rolling_sum`. A constant window can come out a rounding error below zero.

    Args:
        x: Operand of rank 1 or higher; axis 0 is time.
        window: Rows per window, at least 1.
        label_prefix: Prefix for the ``label`` of every emitted node.

    Returns:
        A node with ``T - window + 1`` rows.

    Raises:
        ValueError: If ``window`` is not an int >= 1.
        DimensionalityError: If ``x`` is rank 0.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    mean = rolling_mean(x, window, label_prefix=f"{label_prefix}/mean")
    square = MultiplyNode(x, x, label=f"{label_prefix}/sq")
    mean_square = rolling_mean(square, window, label_prefix=f"{label_prefix}/meansq")
    return _subtract(
        mean_square, MultiplyNode(mean, mean, label=f"{label_prefix}/sqmean"), label=label_prefix
    )


def rolling_corr(
    x: Node,
    y: Node,
    window: int,
    eps: float = 1e-12,
    *,
    label_prefix: str = "rolling_corr",
) -> Node:
    """Correlate two panels column by column over every full window of consecutive rows.

    Computes ``(w*Sxy - Sx*Sy) / sqrt((w*Sxx - Sx**2) * (w*Syy - Sy**2) + eps)`` from five rolling
    sums. Emits ``5 * R + 21`` nodes, where ``R`` is the node count of :func:`rolling_sum`.

    Args:
        x: First operand, of rank 1 or higher; axis 0 is time.
        y: Second operand, of the same shape.
        window: Rows per window, at least 1. A window of 1 has zero variance, so its result is 0.
        eps: Guard added under the square root.
        label_prefix: Prefix for the ``label`` of every emitted node.

    Returns:
        A node with ``T - window + 1`` rows.

    Raises:
        ValueError: If ``window`` is not an int >= 1, or ``eps`` is not positive and finite.
        DimensionalityError: If the operands are rank 0.
        ShapeMismatchError: If the shapes differ, or ``window`` exceeds the number of rows.
    """
    _validate_eps(eps)
    _validate_count("window", window)
    xy = MultiplyNode(x, y, label=f"{label_prefix}/xy")
    _require_rows(x, window, op="rolling_corr")
    xx = MultiplyNode(x, x, label=f"{label_prefix}/xx")
    yy = MultiplyNode(y, y, label=f"{label_prefix}/yy")
    sums = (
        rolling_sum(x, window, label_prefix=f"{label_prefix}/sx"),
        rolling_sum(y, window, label_prefix=f"{label_prefix}/sy"),
        rolling_sum(xx, window, label_prefix=f"{label_prefix}/sxx"),
        rolling_sum(yy, window, label_prefix=f"{label_prefix}/syy"),
        rolling_sum(xy, window, label_prefix=f"{label_prefix}/sxy"),
    )
    return _correlation(window, sums, eps=eps, prefix=label_prefix)


def delta(x: Node, periods: int, *, label_prefix: str = "delta") -> Node:
    """Take the change over a fixed number of rows, ``x[periods:] - x[:-periods]``.

    Emits 4 nodes: two slices and a two-node subtraction.

    Args:
        x: Operand of rank 1 or higher; axis 0 is time.
        periods: Rows to look back, at least 1.
        label_prefix: Prefix for the ``label`` of every emitted node.

    Returns:
        A node with ``T - periods`` rows.

    Raises:
        ValueError: If ``periods`` is not an int >= 1.
        DimensionalityError: If ``x`` is rank 0.
        ShapeMismatchError: If ``x`` has no more than ``periods`` rows.
    """
    _validate_count("periods", periods)
    rows = _require_rows(x, periods + 1, op="delta")
    later = SliceNode(x, periods, rows, label=f"{label_prefix}/later")
    earlier = SliceNode(x, 0, rows - periods, label=f"{label_prefix}/earlier")
    return _subtract(later, earlier, label=label_prefix)


def corr(x: Node, y: Node, eps: float = 1e-12, *, label_prefix: str = "corr") -> Node:
    """Correlate two columns, by the same formula as :func:`rolling_corr`.

    Emits 26 nodes: 8 for the five sums, which are contractions, and 18 for the formula.

    Args:
        x: First column, of shape ``(n, 1)``.
        y: Second column, of the same shape.
        eps: Guard added under the square root.
        label_prefix: Prefix for the ``label`` of every emitted node.

    Returns:
        A ``(1, 1)`` node.

    Raises:
        ValueError: If ``eps`` is not positive and finite.
        DimensionalityError: If either operand is not rank 2.
        ShapeMismatchError: If either operand has more than one column, or the lengths differ.
    """
    _validate_eps(eps)
    shapes = (x.output_shape, y.output_shape)
    where = f"(nodes '{x.display_id}' and '{y.display_id}')"
    if any(len(shape) != 2 for shape in shapes):
        raise DimensionalityError(
            f"corr: operands must be rank-2 columns, got {shapes[0]} and {shapes[1]} {where}"
        )
    if shapes[0] != shapes[1] or shapes[0][1] != 1:
        raise ShapeMismatchError(
            f"corr: operands must both be (n, 1), got {shapes[0]} and {shapes[1]} {where}"
        )
    xt = TransposeNode(x, label=f"{label_prefix}/xt")
    yt = TransposeNode(y, label=f"{label_prefix}/yt")
    ones = InitNode(
        shapes[0], seed=0, dtype=x.dtype, distribution="ones", label=f"{label_prefix}/count"
    )
    sums = (
        DotProductNode(xt, ones, label=f"{label_prefix}/sx"),
        DotProductNode(yt, ones, label=f"{label_prefix}/sy"),
        DotProductNode(xt, x, label=f"{label_prefix}/sxx"),
        DotProductNode(yt, y, label=f"{label_prefix}/syy"),
        DotProductNode(xt, y, label=f"{label_prefix}/sxy"),
    )
    return _correlation(shapes[0][0], sums, eps=eps, prefix=label_prefix)


def quantile(
    x: Node, q: float, *, assume_sorted: bool = False, label_prefix: str = "quantile"
) -> Node:
    """Take a quantile of a vector by linear interpolation, matching ``numpy.quantile``.

    Emits 6 nodes: a sort, the two order statistics around position ``q * (n - 1)``, and their
    weighted sum. The count is the same when the position lands exactly on an element. With
    ``assume_sorted`` it is 5, which lets several tail statistics share one sort.

    Args:
        x: Rank-1 operand.
        q: Quantile in ``[0, 1]``.
        assume_sorted: Skip the sort because ``x`` is already ascending. Not checked: whether it is
            depends on the data.
        label_prefix: Prefix for the ``label`` of every emitted node.

    Returns:
        A ``(1,)`` node.

    Raises:
        ValueError: If ``q`` is not in ``[0, 1]``.
        DimensionalityError: If ``x`` is not rank 1.
    """
    if not 0 <= q <= 1:
        raise ValueError(f"q must be in [0, 1], got {q!r}")
    if len(x.output_shape) != 1:
        raise DimensionalityError(
            f"quantile: operand must be a rank-1 vector, got rank {len(x.output_shape)} "
            f"(node '{x.display_id}')"
        )
    last = x.output_shape[0] - 1
    position = q * last
    low = _math.floor(position)
    high = min(low + 1, last)
    weight = position - low
    ordered = x if assume_sorted else SortNode(x, 0, label=f"{label_prefix}/sorted")
    below = SliceNode(ordered, low, low + 1, label=f"{label_prefix}/below")
    above = SliceNode(ordered, high, high + 1, label=f"{label_prefix}/above")
    return AddNode(
        ScaleNode(below, 1.0 - weight, label=f"{label_prefix}/below_weighted"),
        ScaleNode(above, weight, label=f"{label_prefix}/above_weighted"),
        label=label_prefix,
    )
