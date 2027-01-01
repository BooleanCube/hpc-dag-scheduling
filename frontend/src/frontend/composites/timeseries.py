"""Calculations down a history: lags, returns, cumulative, rolling and exponential statistics.

Axis 0 is time. In a panel, a matrix of dates by assets, every column is handled separately.

Nothing here looks ahead: row ``t`` of a result uses rows up to ``t`` only. Functions that need a
full window of history drop the first rows, where there is none. The *last* row always stays the
last date, so line up results of different lengths from the end: ``x[-n:]``.

Long histories are handled by doubling: from sums over 1 row come sums over 2, 4, 8 and so on. That
takes a number of steps that grows with the logarithm of the length instead of the length itself.
"""

import math
from collections.abc import Callable, Sequence

from frontend.composites.constants import ones
from frontend.composites.elementwise import absolute, cos, log, maximum, minimum, sin
from frontend.composites.reductions import sum_tree
from frontend.dtypes import DType
from frontend.exceptions import DimensionalityError, ShapeMismatchError
from frontend.node import Node, composite, is_integer
from frontend.primitives import concat, sqrt

EPSILON = 1e-12
"""Added to variances before dividing by them, because a constant series has none.

It should be far below the variances in the data, and above their rounding errors. The default suits
deviations from about 1e-4 upwards. For smaller data, multiply the data first or lower ``epsilon``:
otherwise results shrink toward 0. For ``float32``, or data that spreads over thousands, raise it to
about 1e-6 (``float32``) or 1e-15 (``float64``) times the square of that spread.
"""


def guarded(variance: Node, epsilon: float) -> Node:
    """Make a variance safe to divide by. 3 nodes.

    Args:
        variance: Variance, or another quantity that should not be negative.
        epsilon: Positive number to add.

    Returns:
        ``variance + epsilon``.

    Raises:
        ValueError: If ``epsilon`` is not positive and finite.
    """
    if not (math.isfinite(epsilon) and epsilon > 0):
        raise ValueError(f"epsilon must be positive and finite, got {epsilon!r}")
    return variance + epsilon


def _require_history(name: str, x: Node, window: int, *, extra: int = 0) -> None:
    """Check a window or lag, and that the history is long enough for it.

    Args:
        name: Function name, for the message.
        x: Operand.
        window: The window or lag.
        extra: Rows needed beyond the window for one row of results.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        DimensionalityError: If ``x`` is a scalar.
        ShapeMismatchError: If there are too few rows.
    """
    if not is_integer(window) or window < 1:
        raise ValueError(f"{name}: needs a positive number of rows, got {window!r}")
    if not x.shape:
        raise DimensionalityError(f"{name}: needs a history along axis 0, got {x!r}")
    if x.shape[0] < window + extra:
        raise ShapeMismatchError(f"{name}: needs at least {window + extra} rows, got {x!r}")


# ------------------------------------------------------------------------------------------------
# Changes
# ------------------------------------------------------------------------------------------------


@composite
def delta(x: Node, periods: int = 1) -> Node:
    """Subtract the value some rows earlier. 4 nodes.

    Args:
        x: History.
        periods: How many rows earlier.

    Returns:
        ``x[periods:] - x[:-periods]``, with ``periods`` fewer rows.

    Raises:
        ValueError: If ``periods`` is not a positive integer.
        ShapeMismatchError: If there are too few rows.
    """
    _require_history("delta", x, periods, extra=1)
    return x[periods:] - x[:-periods]


@composite
def pct_change(prices: Node, periods: int = 1) -> Node:
    """Turn prices into simple returns. 6 nodes.

    Args:
        prices: History of non-zero prices.
        periods: Rows between the two prices.

    Returns:
        ``prices[periods:] / prices[:-periods] - 1``, with ``periods`` fewer rows.

    Raises:
        ValueError: If ``periods`` is not a positive integer.
        ShapeMismatchError: If there are too few rows.
    """
    _require_history("pct_change", prices, periods, extra=1)
    return prices[periods:] / prices[:-periods] - 1


@composite
def log_returns(prices: Node, periods: int = 1) -> Node:
    """Turn prices into logarithmic returns. 37 nodes.

    For ``float32`` prices prefer :func:`pct_change`: the error of :func:`log` there, about 1e-5,
    is large compared with a daily return.

    Args:
        prices: History of positive prices.
        periods: Rows between the two prices.

    Returns:
        ``log(prices[periods:]) - log(prices[:-periods])``, with ``periods`` fewer rows.

    Raises:
        ValueError: If ``periods`` is not a positive integer.
        ShapeMismatchError: If there are too few rows.
    """
    _require_history("log_returns", prices, periods, extra=1)
    return delta(log(prices), periods)


# ------------------------------------------------------------------------------------------------
# Cumulative
# ------------------------------------------------------------------------------------------------


def _accumulate(x: Node, combine: Callable[[Node, Node, int], Node]) -> Node:
    """Combine every row with all rows before it, by doubling.

    After each round, a row covers twice as many of the rows that end with it.

    Args:
        x: History.
        combine: Joins the rows ending at ``t`` with the rows ending ``span`` earlier. Called with
            both and ``span``.

    Returns:
        A history of the same length, after ``ceil(log2(rows))`` rounds.
    """
    _require_history("cumulative", x, 1)
    span = 1
    while span < x.shape[0]:
        x = concat([x[:span], combine(x[span:], x[:-span], span)])
        span *= 2
    return x


@composite
def cumulative_sum(x: Node) -> Node:
    """Add up all rows so far. ``5 * ceil(log2(rows))`` nodes.

    Args:
        x: History.

    Returns:
        A history of the same length.

    Raises:
        DimensionalityError: If ``x`` is a scalar.
    """
    return _accumulate(x, lambda current, earlier, _: current + earlier)


@composite
def cumulative_product(x: Node) -> Node:
    """Multiply all rows so far. ``5 * ceil(log2(rows))`` nodes.

    Args:
        x: History. Of returns, use ``cumulative_product(returns + 1)`` for the growth of 1 unit.

    Returns:
        A history of the same length.

    Raises:
        DimensionalityError: If ``x`` is a scalar.
    """
    return _accumulate(x, lambda current, earlier, _: current * earlier)


@composite
def cumulative_maximum(x: Node) -> Node:
    """Take the highest value so far. ``11 * ceil(log2(rows))`` nodes.

    Args:
        x: History.

    Returns:
        A history of the same length.

    Raises:
        DimensionalityError: If ``x`` is a scalar.
    """
    return _accumulate(x, lambda current, earlier, _: maximum(current, earlier))


@composite
def decayed_sum(x: Node, decay: float) -> Node:
    """Add up all rows so far, shrinking older ones: ``y[t] = decay * y[t - 1] + x[t]``.

    With random ``x``, this simulates an autoregressive (AR(1)) process.
    ``6 * ceil(log2(rows))`` nodes.

    Args:
        x: History.
        decay: Factor applied for each row of age, between 0 and 1.

    Returns:
        A history of the same length.

    Raises:
        ValueError: If ``decay`` is not between 0 and 1.
        DimensionalityError: If ``x`` is a scalar.
    """
    if not 0 <= decay <= 1:
        raise ValueError(f"decayed_sum: decay must be between 0 and 1, got {decay!r}")
    return _accumulate(x, lambda current, earlier, span: current + earlier * decay**span)


@composite
def ewma(x: Node, half_life: float) -> Node:
    """Average all rows so far, giving older ones exponentially less weight.

    Matches ``pandas.DataFrame.ewm(halflife=half_life).mean()``.
    ``12 * ceil(log2(rows)) + 2`` nodes.

    Args:
        x: History.
        half_life: Rows after which a weight has halved.

    Returns:
        A history of the same length.

    Raises:
        ValueError: If ``half_life`` is not positive.
        DimensionalityError: If ``x`` is a scalar.
    """
    if not half_life > 0:
        raise ValueError(f"ewma: half_life must be positive, got {half_life!r}")
    decay = 0.5 ** (1 / half_life)
    return decayed_sum(x, decay) / decayed_sum(ones(x.shape, dtype=x.dtype), decay)


@composite
def ewm_volatility(returns: Node, half_life: float) -> Node:
    """Estimate volatility from exponentially weighted squared returns, as RiskMetrics does.

    2 nodes more than :func:`ewma`.

    Args:
        returns: History of returns, assumed to have mean 0.
        half_life: Rows after which a weight has halved.

    Returns:
        A history of the same length.

    Raises:
        ValueError: If ``half_life`` is not positive.
        DimensionalityError: If ``returns`` is a scalar.
    """
    return sqrt(ewma(returns * returns, half_life))


# ------------------------------------------------------------------------------------------------
# Rolling windows. T rows in, T - window + 1 rows out.
# ------------------------------------------------------------------------------------------------


@composite
def rolling_sum(x: Node, window: int) -> Node:
    """Add up every window of consecutive rows.

    ``R = 3 * floor(log2(window)) + 2 * popcount(window) - 1`` nodes: 15 for a window of 20.

    Args:
        x: History.
        window: Rows per window.

    Returns:
        A history with ``window - 1`` fewer rows.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    _require_history("rolling_sum", x, window)
    doubled = [x]  # doubled[k] holds the sums over 2**k rows
    for level in range(window.bit_length() - 1):
        doubled.append(doubled[-1][: -(2**level)] + doubled[-1][2**level :])

    # A window of 20 is a window of 16 followed by one of 4.
    rows = x.shape[0] - window + 1
    pieces: list[Node] = []
    offset = 0
    for level in reversed(range(window.bit_length())):
        if window >> level & 1:
            pieces.append(doubled[level][offset : offset + rows])
            offset += 2**level
    return sum_tree(pieces)


@composite
def rolling_mean(x: Node, window: int) -> Node:
    """Average every window. ``R + 1`` nodes, with ``R`` from :func:`rolling_sum`.

    Args:
        x: History.
        window: Rows per window.

    Returns:
        A history with ``window - 1`` fewer rows.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    return rolling_sum(x, window) / window


def _from_first_row(x: Node) -> Node:
    """Subtract the first row from every row. 5 nodes.

    Variances and covariances stay the same, but lose far fewer digits when the values are large
    compared with their spread, as prices are. A constant column becomes exactly 0.

    Args:
        x: History.

    Returns:
        A history of the same shape.

    Raises:
        DimensionalityError: If ``x`` is not a vector or matrix.
    """
    return x - ones((x.shape[0], 1), dtype=x.dtype) @ x[:1]


def _window_moments(x: Node, window: int) -> tuple[Node, Node]:
    """Take the mean and population variance of every window. ``2 * R + 8`` nodes.

    Args:
        x: History, from :func:`_from_first_row`.
        window: Rows per window.

    Returns:
        The means and the variances. Rounding can turn a variance of 0 slightly negative, so the
        absolute value is taken.
    """
    average = rolling_mean(x, window)
    return average, absolute(rolling_mean(x * x, window) - average * average)


@composite
def rolling_cov(x: Node, y: Node, window: int) -> Node:
    """Take the population covariance of every window. ``3 * R + 17`` nodes.

    Args:
        x: First history, a vector or matrix.
        y: Second history, of the same shape.
        window: Rows per window.

    Returns:
        A history with ``window - 1`` fewer rows.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        DimensionalityError: If ``x`` is not a vector or matrix.
        ShapeMismatchError: If the shapes differ, or ``window`` exceeds the number of rows.
    """
    _require_history("rolling_cov", x, window)
    _require_history("rolling_cov", y, window)
    x, y = _from_first_row(x), _from_first_row(y)
    means = rolling_mean(x, window) * rolling_mean(y, window)
    return rolling_mean(x * y, window) - means


@composite
def rolling_var(x: Node, window: int) -> Node:
    """Take the population variance of every window. ``2 * R + 13`` nodes.

    Args:
        x: History, a vector or matrix.
        window: Rows per window.

    Returns:
        A history with ``window - 1`` fewer rows, never negative.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        DimensionalityError: If ``x`` is not a vector or matrix.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    _require_history("rolling_var", x, window)
    return _window_moments(_from_first_row(x), window)[1]


@composite
def rolling_std(x: Node, window: int, *, epsilon: float = EPSILON) -> Node:
    """Take the population standard deviation of every window. ``2 * R + 17`` nodes.

    Args:
        x: History, a vector or matrix.
        window: Rows per window.
        epsilon: Added to the variance. See :data:`EPSILON`.

    Returns:
        A history with ``window - 1`` fewer rows.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        DimensionalityError: If ``x`` is not a vector or matrix.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    return sqrt(guarded(rolling_var(x, window), epsilon))


@composite
def rolling_zscore(x: Node, window: int, *, epsilon: float = EPSILON) -> Node:
    """Measure how many standard deviations each row is from the mean of the window ending there.

    ``2 * R + 21`` nodes.

    Args:
        x: History, a vector or matrix.
        window: Rows per window.
        epsilon: Added to the variance. See :data:`EPSILON`.

    Returns:
        A history with ``window - 1`` fewer rows.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        DimensionalityError: If ``x`` is not a vector or matrix.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    _require_history("rolling_zscore", x, window)
    x = _from_first_row(x)
    average, variance = _window_moments(x, window)
    return (x[window - 1 :] - average) / sqrt(guarded(variance, epsilon))


@composite
def rolling_corr(x: Node, y: Node, window: int, *, epsilon: float = EPSILON) -> Node:
    """Correlate two histories over every window. ``5 * R + 41`` nodes.

    Args:
        x: First history, a vector or matrix.
        y: Second history, of the same shape.
        window: Rows per window.
        epsilon: Added to each variance. See :data:`EPSILON`.

    Returns:
        A history with ``window - 1`` fewer rows. 0 where a window is constant.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        DimensionalityError: If ``x`` is not a vector or matrix.
        ShapeMismatchError: If the shapes differ, or ``window`` exceeds the number of rows.
    """
    _require_history("rolling_corr", x, window)
    _require_history("rolling_corr", y, window)
    x, y = _from_first_row(x), _from_first_row(y)
    (mean_x, var_x), (mean_y, var_y) = _window_moments(x, window), _window_moments(y, window)
    covariance = rolling_mean(x * y, window) - mean_x * mean_y
    return covariance / (sqrt(guarded(var_x, epsilon)) * sqrt(guarded(var_y, epsilon)))


@composite
def rolling_beta(y: Node, x: Node, window: int, *, epsilon: float = EPSILON) -> Node:
    """Regress one history on another over every window, and return the slope. ``4 * R + 28`` nodes.

    Args:
        y: Dependent history, such as an asset's returns. A vector or matrix.
        x: Explaining history of the same shape, such as the market's returns.
        window: Rows per window.
        epsilon: Added to the variance of ``x``. See :data:`EPSILON`.

    Returns:
        A history with ``window - 1`` fewer rows.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        DimensionalityError: If ``x`` is not a vector or matrix.
        ShapeMismatchError: If the shapes differ, or ``window`` exceeds the number of rows.
    """
    _require_history("rolling_beta", y, window)
    _require_history("rolling_beta", x, window)
    y, x = _from_first_row(y), _from_first_row(x)
    mean_x, var_x = _window_moments(x, window)
    covariance = rolling_mean(x * y, window) - mean_x * rolling_mean(y, window)
    return covariance / guarded(var_x, epsilon)


def _rolling_extreme(x: Node, window: int, pick: Callable[[Node, Node], Node]) -> Node:
    """Take the largest or smallest value of every window, by doubling.

    Args:
        x: History.
        window: Rows per window.
        pick: ``maximum`` or ``minimum``.

    Returns:
        A history with ``window - 1`` fewer rows.
    """
    span = 1
    while 2 * span <= window:
        x = pick(x[:-span], x[span:])
        span *= 2
    # Two windows of `span` rows cover the whole window. That they may overlap does not matter.
    rest = window - span
    return pick(x[:-rest], x[rest:]) if rest else x


@composite
def rolling_max(x: Node, window: int) -> Node:
    """Take the largest value of every window. 9 nodes for each of ``ceil(log2(window))`` steps.

    Args:
        x: History.
        window: Rows per window.

    Returns:
        A history with ``window - 1`` fewer rows.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    _require_history("rolling_max", x, window)
    return _rolling_extreme(x, window, maximum)


@composite
def rolling_min(x: Node, window: int) -> Node:
    """Take the smallest value of every window. 10 nodes for each of ``ceil(log2(window))`` steps.

    Args:
        x: History.
        window: Rows per window.

    Returns:
        A history with ``window - 1`` fewer rows.

    Raises:
        ValueError: If ``window`` is not a positive integer.
        ShapeMismatchError: If ``window`` exceeds the number of rows.
    """
    _require_history("rolling_min", x, window)
    return _rolling_extreme(x, window, minimum)


@composite
def rolling_weighted_sum(x: Node, weights: Sequence[float]) -> Node:
    """Add up every window with a weight for each position: a filter, or convolution.

    ``3 * len(weights) - 1`` nodes.

    Args:
        x: History.
        weights: One weight per row of the window, oldest first.

    Returns:
        A history with ``len(weights) - 1`` fewer rows.

    Raises:
        ValueError: If there are no weights.
        ShapeMismatchError: If there are more weights than rows.
    """
    _require_history("rolling_weighted_sum", x, len(weights))
    rows = x.shape[0] - len(weights) + 1
    return sum_tree([x[i : i + rows] * weight for i, weight in enumerate(weights)])


# ------------------------------------------------------------------------------------------------
# Time and frequency
# ------------------------------------------------------------------------------------------------


@composite
def time_index(rows: int, *, dtype: DType = "float64") -> Node:
    """Create the column 0, 1, 2, ..., for example to fit a trend.

    ``5 * ceil(log2(rows)) + 4`` nodes.

    Args:
        rows: Length of the column.
        dtype: Element type.

    Returns:
        A column of shape ``(rows, 1)``.
    """
    return cumulative_sum(ones((rows, 1), dtype=dtype)) - 1


@composite
def fourier(x: Node) -> tuple[Node, Node]:
    """Take the discrete Fourier transform of each column, by its definition.

    This multiplies by a ``(rows, rows)`` matrix, so it suits histories of a few thousand
    rows at most; for ``float32``, 4096, beyond which the angles lose digits.
    ``5 * ceil(log2(rows)) + 100`` nodes.

    Args:
        x: Matrix of shape ``(rows, columns)``.

    Returns:
        The real and imaginary parts, each shaped like ``x``. The power spectrum is
        ``real ** 2 + imaginary ** 2``.

    Raises:
        DimensionalityError: If ``x`` is not a matrix.
    """
    if len(x.shape) != 2:
        raise DimensionalityError(f"fourier: needs a matrix, got {x!r}")
    rows = x.shape[0]
    index = time_index(rows, dtype=x.dtype)
    angles = (index @ index.T) % rows * (-2 * math.pi / rows)
    return cos(angles) @ x, sin(angles) @ x
