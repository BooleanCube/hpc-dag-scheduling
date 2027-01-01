"""Calculations across assets, on each date separately.

A panel is a matrix of dates by assets, so these work along axis 1.
:func:`~frontend.primitives.pct_rank` belongs here too.
"""

from typing import Final

from frontend.composites.elementwise import absolute, maximum, minimum
from frontend.composites.linalg import regress
from frontend.composites.reductions import center, expand, mean, quantile, total
from frontend.composites.timeseries import EPSILON, guarded
from frontend.exceptions import ShapeMismatchError
from frontend.node import Node, composite
from frontend.primitives import pct_rank, require_matrix, sort, sqrt

_PENALTY: Final = {"float64": 1e-9, "float32": 1e-5}
"""Default penalty of :func:`neutralize`: small, yet well above rounding errors."""


@composite
def zscore(panel: Node, *, axis: int = 1, epsilon: float = EPSILON) -> Node:
    """Give every date mean 0 and standard deviation 1. 18 nodes.

    Args:
        panel: Matrix.
        axis: 1 to work across assets on each date, 0 to work down each asset's whole history. The
            latter uses future dates.
        epsilon: Added to the variance, in case all values are equal. See
            :data:`~frontend.composites.timeseries.EPSILON`.

    Returns:
        A matrix of the same shape.

    Raises:
        DimensionalityError: If ``panel`` is not a matrix.
    """
    centered = center(panel, axis)
    length = panel.shape[axis]
    spread = sqrt(guarded(total(centered * centered, axis) / length, epsilon))
    return centered / expand(spread, length, axis)


@composite
def winsorize(panel: Node, tail: float) -> Node:
    """Pull extreme values on each date in to a quantile. 30 nodes.

    Args:
        panel: Matrix.
        tail: Share of assets affected at each end, such as 0.01.

    Returns:
        A matrix of the same shape. The limits are accurate to the rounding error of the value they
        replace, as for :func:`~frontend.composites.elementwise.maximum`.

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
def neutralize(panel: Node, exposures: Node, *, penalty: float | None = None) -> Node:
    """Remove from each date whatever a set of exposures explains. 24 nodes.

    Regresses each date's values on the exposures and keeps the residuals. The exposures are scaled
    to columns of length 1 first, so their units do not matter.

    Args:
        panel: Matrix of shape ``(dates, assets)``, such as a signal.
        exposures: Matrix of shape ``(assets, factors)``, such as industries and betas.
        penalty: Ridge penalty for the scaled exposures, in case some are redundant. By default
            1e-9, or 1e-5 for ``float32``.

    Returns:
        A matrix shaped like ``panel``.

    Raises:
        DimensionalityError: If an operand is not a matrix.
        ShapeMismatchError: If the numbers of assets differ.
    """
    require_matrix("neutralize", exposures)
    if penalty is None:
        penalty = _PENALTY[exposures.dtype]
    length = sqrt(guarded(total(exposures * exposures, axis=0), EPSILON))
    exposures = exposures / expand(length, exposures.shape[0], axis=0)
    by_asset = panel.T
    explained = exposures @ regress(exposures, by_asset, penalty=penalty)
    return (by_asset - explained).T


@composite
def dollar_neutral_weights(signal: Node, *, epsilon: float = EPSILON) -> Node:
    """Turn a signal into positions that sum to 0, with absolute values summing to 1. 17 nodes.

    Args:
        signal: Matrix of shape ``(dates, assets)``.
        epsilon: Added to the sum, in case all signals are equal. Raise it for signals in the
            thousands.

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
    """Correlate two matrices, column by column or row by row. 36 nodes.

    Args:
        x: First matrix.
        y: Second matrix, of the same shape.
        axis: 0 to correlate matching columns, 1 to correlate matching rows.
        epsilon: Added to each variance, in case a line is constant, which gives 0. See
            :data:`~frontend.composites.timeseries.EPSILON`.

    Returns:
        Shape ``(1, columns)`` for axis 0, ``(rows, 1)`` for axis 1.

    Raises:
        DimensionalityError: If the operands are not matrices.
        ShapeMismatchError: If the shapes differ.
    """
    if x.shape != y.shape:
        raise ShapeMismatchError(f"corr: shapes must match exactly, got {x!r} and {y!r}")
    x, y = center(x, axis), center(y, axis)
    deviation_x = sqrt(guarded(mean(x * x, axis), epsilon))
    deviation_y = sqrt(guarded(mean(y * y, axis), epsilon))
    return mean(x * y, axis) / (deviation_x * deviation_y)


@composite
def information_coefficient(signal: Node, forward_returns: Node) -> Node:
    """Measure on each date how well a signal ranked the returns that followed. 38 nodes.

    Equal signals are ranked in the order of the columns, so a signal with many equal values gets a
    correlation that depends on that order.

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
