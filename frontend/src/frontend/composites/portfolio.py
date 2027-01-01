"""Covariance estimates, portfolio weights and risk measures.

Weights are columns of shape ``(assets, 1)``. Returns are matrices of shape ``(dates, assets)``.
"""

import math

from frontend.composites.constants import eye, ones
from frontend.composites.elementwise import maximum
from frontend.composites.linalg import diagonal, gram, solve_spd
from frontend.composites.reductions import center, expand, mean, quantile, smallest, total
from frontend.composites.timeseries import (
    EPSILON,
    cumulative_maximum,
    cumulative_product,
    guarded,
)
from frontend.exceptions import DimensionalityError
from frontend.node import Node, composite
from frontend.primitives import require_matrix, sort, sqrt


@composite
def covariance(returns: Node) -> Node:
    """Estimate the covariance of the columns, dividing by the number of rows. 10 nodes.

    With no more rows than columns the result is singular: use :func:`shrink` before solving.

    Args:
        returns: Matrix of shape ``(dates, assets)``.

    Returns:
        A matrix of shape ``(assets, assets)``.

    Raises:
        DimensionalityError: If ``returns`` is not a matrix.
    """
    return gram(center(returns, axis=0)) / returns.shape[0]


@composite
def correlation(returns: Node, *, epsilon: float = EPSILON) -> Node:
    """Estimate the correlation matrix of the columns. 21 nodes.

    Args:
        returns: Matrix of shape ``(dates, assets)``.
        epsilon: Added to the variances, in case a column is constant.

    Returns:
        A matrix of shape ``(assets, assets)``.

    Raises:
        DimensionalityError: If ``returns`` is not a matrix.
    """
    cov = covariance(returns)
    volatility = sqrt(guarded(diagonal(cov), epsilon))
    return cov / (volatility @ volatility.T)


@composite
def shrink(cov: Node, intensity: float) -> Node:
    """Shrink a covariance matrix toward its own diagonal, which makes it invertible. 5 nodes.

    Args:
        cov: Matrix of shape ``(assets, assets)``.
        intensity: 0 changes nothing, 1 removes all correlation.

    Returns:
        A matrix of the same shape.

    Raises:
        ValueError: If ``intensity`` is not between 0 and 1.
        DimensionalityError: If ``cov`` is not a matrix.
        ShapeMismatchError: If ``cov`` is not square.
    """
    if not 0 <= intensity <= 1:
        raise ValueError(f"shrink: intensity must be between 0 and 1, got {intensity!r}")
    require_matrix("shrink", cov, square=True)
    diagonal_only = cov * eye(cov.shape[0], dtype=cov.dtype)
    return cov * (1 - intensity) + diagonal_only * intensity


@composite
def minimum_variance_weights(cov: Node) -> Node:
    """Find the fully invested portfolio with the least variance. 9 nodes.

    Args:
        cov: Positive-definite matrix of shape ``(assets, assets)``.

    Returns:
        A column of weights that sum to 1. Some may be negative.

    Raises:
        DimensionalityError: If ``cov`` is not a matrix.
        ShapeMismatchError: If ``cov`` is not square.
        ValueError: If ``cov`` is a random input, which is not positive-definite.
    """
    require_matrix("minimum_variance_weights", cov, square=True)
    raw = solve_spd(cov, ones((cov.shape[0], 1), dtype=cov.dtype))
    return raw / expand(total(raw, axis=0), cov.shape[0], axis=0)


@composite
def mean_variance_weights(cov: Node, forecast: Node, *, risk_aversion: float = 1.0) -> Node:
    """Find the portfolio with the best trade-off between forecast return and variance. 4 nodes.

    Maximizes ``w.T @ forecast - risk_aversion / 2 * w.T @ cov @ w`` without constraints.

    Args:
        cov: Positive-definite matrix of shape ``(assets, assets)``.
        forecast: Column of expected returns.
        risk_aversion: Higher values give smaller positions.

    Returns:
        A column of weights.

    Raises:
        DimensionalityError: If ``cov`` is not a matrix.
        ShapeMismatchError: If ``cov`` is not square, or the numbers of assets differ.
        ValueError: If ``cov`` is a random input, which is not positive-definite.
    """
    return solve_spd(cov, forecast) / risk_aversion


@composite
def portfolio_volatility(weights: Node, cov: Node) -> Node:
    """Compute the standard deviation of a portfolio's return. 4 nodes.

    Args:
        weights: Column of shape ``(assets, 1)``.
        cov: Matrix of shape ``(assets, assets)``.

    Returns:
        A matrix of shape ``(1, 1)``.

    Raises:
        DimensionalityError: If ``weights`` is not a column.
        ShapeMismatchError: If the numbers of assets differ.
    """
    if len(weights.shape) != 2 or weights.shape[1] != 1:
        raise DimensionalityError(
            f"portfolio_volatility: weights must be a column, got {weights!r}"
        )
    return sqrt(weights.T @ (cov @ weights))


@composite
def sharpe_ratio(returns: Node, *, periods_per_year: int = 252, epsilon: float = EPSILON) -> Node:
    """Compute each column's annualized mean return per unit of volatility. 17 nodes.

    Args:
        returns: Matrix of shape ``(dates, strategies)``.
        periods_per_year: Dates in a year.
        epsilon: Added to the variance, in case returns are constant.

    Returns:
        A row of shape ``(1, strategies)``.

    Raises:
        DimensionalityError: If ``returns`` is not a matrix.
    """
    average = mean(returns, axis=0)
    deviation = returns - expand(average, returns.shape[0], axis=0)
    volatility = sqrt(guarded(mean(deviation * deviation, axis=0), epsilon))
    return average / volatility * math.sqrt(periods_per_year)


@composite
def drawdown(returns: Node) -> Node:
    """Track how far below its highest value so far each column's wealth is.

    The starting wealth counts too, so a loss in the first row is a drawdown.
    ``16 * ceil(log2(rows)) + 17`` nodes.

    Args:
        returns: History of simple returns, each above -1.

    Returns:
        A history of the same shape, with values between -1 and 0.

    Raises:
        DimensionalityError: If ``returns`` is a scalar.
    """
    wealth = cumulative_product(returns + 1)
    return wealth / maximum(cumulative_maximum(wealth), 1) - 1


@composite
def max_drawdown(returns: Node) -> Node:
    """Find the largest loss from a peak. 2 nodes more than :func:`drawdown`.

    Args:
        returns: History of simple returns, each above -1.

    Returns:
        A tensor whose extent along axis 0 is 1, with values between -1 and 0.

    Raises:
        DimensionalityError: If ``returns`` is a scalar.
    """
    return smallest(drawdown(returns), axis=0)


def _require_level(name: str, profits: Node, level: float) -> None:
    """Check the operands of a tail risk measure.

    Args:
        name: Function name, for the message.
        profits: Operand.
        level: Confidence level.

    Raises:
        DimensionalityError: If ``profits`` is not a vector.
        ValueError: If ``level`` is not between 0 and 1.
    """
    if len(profits.shape) != 1:
        raise DimensionalityError(f"{name}: needs a vector of profits, got {profits!r}")
    if not 0 < level < 1:
        raise ValueError(f"{name}: level must be between 0 and 1, got {level!r}")


@composite
def value_at_risk(profits: Node, level: float = 0.99) -> Node:
    """Find the loss that is exceeded only rarely. 7 nodes.

    Args:
        profits: Vector with the profit in each scenario. Losses are negative.
        level: Share of scenarios whose loss is no larger.

    Returns:
        A vector of length 1. A loss is a positive number.

    Raises:
        DimensionalityError: If ``profits`` is not a vector.
        ValueError: If ``level`` is not between 0 and 1.
    """
    _require_level("value_at_risk", profits, level)
    return -quantile(profits, 1 - level)


@composite
def expected_shortfall(profits: Node, level: float = 0.99) -> Node:
    """Average the losses in the worst scenarios. 5 nodes.

    Args:
        profits: Vector with the profit in each scenario. Losses are negative.
        level: Share of scenarios left out. The worst scenario is always used.

    Returns:
        A vector of length 1. A loss is a positive number.

    Raises:
        DimensionalityError: If ``profits`` is not a vector.
        ValueError: If ``level`` is not between 0 and 1.
    """
    _require_level("expected_shortfall", profits, level)
    count = max(1, round((1 - level) * profits.shape[0]))
    worst = sort(profits)[:count]
    return ones((1, count), dtype=profits.dtype) @ worst / -count
