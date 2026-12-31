"""Calculations across assets, on each date separately.

A panel is a matrix of dates by assets, so these work along axis 1.
:func:`~frontend.primitives.pct_rank` belongs here too.
"""

from frontend.composites.elementwise import absolute, maximum, minimum
from frontend.composites.linalg import regress
from frontend.composites.reductions import center, expand, quantile, total
from frontend.composites.timeseries import EPSILON, correlation_from_sums, guarded
from frontend.exceptions import ShapeMismatchError
from frontend.node import Node, composite
from frontend.primitives import pct_rank, sort, sqrt


@composite
def zscore(panel: Node, *, axis: int = 1, epsilon: float = EPSILON) -> Node:
    """Give every date mean 0 and standard deviation 1. 18 nodes.

    Args:
        panel: Matrix.
        axis: 1 to work across assets on each date, 0 to work down each asset's whole history. The
            latter uses future dates.
        epsilon: Added to the variance, in case all values are equal.

    Returns:
        A matrix of the same shape.

    Raises:
        DimensionalityError: If ``panel`` is not a matrix.
    """
    length = panel.shape[axis]
    centered = center(panel, axis)
    spread = sqrt(guarded(total(centered * centered, axis) / length, epsilon))
    return centered / expand(spread, length, axis)


@composite
def winsorize(panel: Node, tail: float) -> Node:
    """Pull extreme values on each date in to a quantile. 30 nodes.

    Args:
        panel: Matrix.
        tail: Share of assets affected at each end, such as 0.01.

    Returns:
        A matrix of the same shape.

    Raises:
        ValueError: If ``tail`` is not between 0 and 0.5.
        DimensionalityError: If ``panel`` is not a matrix.
    """
    if not 0 <= tail < 0.5:
        raise ValueError(f"winsorize: tail must be in [0, 0.5), got {tail!r}")
    ordered = sort(panel, axis=1)
    low = expand(quantile(ordered, tail, 1, is_sorted=True), panel.shape[1], axis=1)
    high = expand(quantile(ordered, 1 - tail, 1, is_sorted=True), panel.shape[1], axis=1)
    return minimum(maximum(panel, low), high)


@composite
def neutralize(panel: Node, exposures: Node, *, penalty: float = 1e-9) -> Node:
    """Remove from each date whatever a set of exposures explains. 14 nodes.

    Regresses each date's values on the exposures and keeps the residuals.

    Args:
        panel: Matrix of shape ``(dates, assets)``, such as a signal.
        exposures: Matrix of shape ``(assets, factors)``, such as industries and betas.
        penalty: Added to the regression in case exposures are redundant.

    Returns:
        A matrix shaped like ``panel``.

    Raises:
        DimensionalityError: If an operand is not a matrix.
        ShapeMismatchError: If the numbers of assets differ.
    """
    by_asset = panel.T
    explained = exposures @ regress(exposures, by_asset, penalty=penalty)
    return (by_asset - explained).T


@composite
def dollar_neutral_weights(signal: Node, *, epsilon: float = EPSILON) -> Node:
    """Turn a signal into positions that sum to 0, with absolute values summing to 1. 17 nodes.

    Args:
        signal: Matrix of shape ``(dates, assets)``.
        epsilon: Added to the sum, in case all signals are equal.

    Returns:
        A matrix of the same shape.

    Raises:
        DimensionalityError: If ``signal`` is not a matrix.
    """
    centered = center(signal, axis=1)
    gross = guarded(total(absolute(centered), axis=1), epsilon)
    return centered / expand(gross, signal.shape[1], axis=1)


@composite
def corr(x: Node, y: Node, *, axis: int = 0, epsilon: float = EPSILON) -> Node:
    """Correlate two matrices, column by column or row by row. 31 nodes.

    Args:
        x: First matrix.
        y: Second matrix, of the same shape.
        axis: 0 to correlate matching columns, 1 to correlate matching rows.
        epsilon: Added to the product of the variances, in case a line is constant.

    Returns:
        Shape ``(1, columns)`` for axis 0, ``(rows, 1)`` for axis 1.

    Raises:
        DimensionalityError: If the operands are not matrices.
        ShapeMismatchError: If the shapes differ.
    """
    if x.shape != y.shape:
        raise ShapeMismatchError(f"corr: shapes must match exactly, got {x!r} and {y!r}")
    sums = [total(values, axis) for values in (x, y, x * x, y * y, x * y)]
    sx, sy, sxx, syy, sxy = sums
    return correlation_from_sums(x.shape[axis], sx, sy, sxx, syy, sxy, epsilon)


@composite
def information_coefficient(signal: Node, forward_returns: Node) -> Node:
    """Measure on each date how well a signal ranked the returns that followed. 33 nodes.

    Args:
        signal: Matrix of shape ``(dates, assets)``.
        forward_returns: Returns of the period *after* each date, of the same shape.

    Returns:
        A column of shape ``(dates, 1)`` with the rank correlation of each date.

    Raises:
        DimensionalityError: If the operands are not matrices.
        ShapeMismatchError: If the shapes differ.
    """
    return corr(pct_rank(signal, axis=1), pct_rank(forward_returns, axis=1), axis=1)
