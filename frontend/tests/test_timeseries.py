"""Numeric tests for lags, cumulative, rolling and exponential statistics, against plain loops."""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from numpy_engine import evaluate, run

import frontend as fe
from frontend import DimensionalityError, Graph, Node, ShapeMismatchError, init
from frontend.dtypes import DTYPES, DType

Array = npt.NDArray[Any]
RNG = np.random.default_rng(4)
X, Y = RNG.standard_normal((40, 3)), RNG.standard_normal((40, 3))
PRICES = 100 * np.exp(np.cumsum(0.01 * X, axis=0))
x, y = init((40, 3), seed=1, name="x"), init((40, 3), seed=2, name="y")
WINDOWS = [1, 2, 3, 5, 7, 10, 16, 20, 31, 40]


def rolling(function: Callable[..., Any], window: int, *series: Array) -> Array:
    """Apply a function to every window, one at a time."""
    ends = range(window, len(series[0]) + 1)
    return np.array([function(*(s[end - window : end] for s in series)) for end in ends])


def covariance(a: Array, b: Array) -> Any:
    return ((a - a.mean(0)) * (b - b.mean(0))).mean(0)


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize(
    ("function", "reference"),
    [
        (fe.rolling_sum, lambda a: a.sum(0)),
        (fe.rolling_mean, lambda a: a.mean(0)),
        (fe.rolling_var, lambda a: a.var(0)),
        (fe.rolling_max, lambda a: a.max(0)),
        (fe.rolling_min, lambda a: a.min(0)),
    ],
)
def test_rolling(function: Callable[..., Node], reference: Any, window: int) -> None:
    got = run(function(x, window), x=X)
    assert np.allclose(got, rolling(reference, window, X), rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("window", [w for w in WINDOWS if w > 2])
def test_rolling_with_a_guard(window: int) -> None:
    """Over 2 rows a variance can be small enough for ``epsilon`` to show, so start at 3."""

    def zscore(a: Array) -> Any:
        return (a[-1] - a.mean(0)) / a.std(0)

    def corr(a: Array, b: Array) -> Any:
        return covariance(a, b) / (a.std(0) * b.std(0))

    def beta(a: Array, b: Array) -> Any:
        return covariance(a, b) / b.var(0)

    for node, expected in (
        (fe.rolling_std(x, window), rolling(lambda a: a.std(0), window, X)),
        (fe.rolling_zscore(x, window), rolling(zscore, window, X)),
        (fe.rolling_cov(x, y, window), rolling(covariance, window, X, Y)),
        (fe.rolling_corr(x, y, window), rolling(corr, window, X, Y)),
        (fe.rolling_beta(x, y, window), rolling(beta, window, X, Y)),
    ):
        assert np.allclose(run(node, x=X, y=Y), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("value", [1.0, 0.7, 1.1, 100.1, 12345.6])
def test_a_constant_series_gives_zero_not_nan(value: float, dtype: DType) -> None:
    """Values such as 0.7 matter: unlike 1, their sums and squares are rounded."""
    a, b = (init((40, 3), seed=1, dtype=dtype, name=name) for name in "xy")
    flat = np.full((40, 3), value)
    for node in (fe.rolling_corr(a, b, 20), fe.rolling_beta(b, a, 20), fe.rolling_zscore(a, 20)):
        assert np.array_equal(run(node, x=flat, y=Y), np.zeros((21, 3)))
    assert np.allclose(run(fe.rolling_std(a, 20), x=flat), 1e-6)
    assert np.allclose(run(fe.corr(a, b), x=flat, y=Y), 0, atol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_price_that_stops_moving_gives_no_nan(dtype: DType) -> None:
    prices = 100 + np.cumsum(np.random.default_rng(5).standard_normal((60, 200)), axis=0)
    prices[35:] = prices[35]
    node = init((60, 200), seed=1, dtype=dtype, name="p")
    for result in (fe.rolling_var(node, 20), fe.rolling_std(node, 20)):
        assert (run(result, p=prices) >= 0).all()


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e3])
@pytest.mark.parametrize("offset", [0.0, 1e6])
def test_statistics_do_not_depend_on_scale_or_offset(scale: float, offset: float) -> None:
    """Basis-point returns and price levels must both work with the default ``epsilon``."""
    a, b = X * scale + offset, Y * scale + offset

    def corr(p: Array, q: Array) -> Any:
        return covariance(p, q) / (p.std(0) * q.std(0))

    for node, expected in (
        (fe.rolling_corr(x, y, 20), rolling(corr, 20, a, b)),
        (fe.rolling_std(x, 20) / scale, rolling(lambda p: p.std(0) / scale, 20, a)),
        (fe.corr(x, y), corr(a, b)[None]),
    ):
        assert np.allclose(run(node, x=a, y=b), expected, rtol=1e-3, atol=1e-3)


def test_epsilon_is_added_to_the_variance() -> None:
    """With a large ``epsilon``, where it enters the formula shows in the result."""
    var_x, var_y = (rolling(lambda a: a.var(0), 20, values) for values in (X, Y))
    cov = rolling(covariance, 20, X, Y)
    std = run(fe.rolling_std(x, 20, epsilon=0.5), x=X)
    assert np.allclose(std, np.sqrt(var_x + 0.5))
    corr = run(fe.rolling_corr(x, y, 20, epsilon=0.5), x=X, y=Y)
    assert np.allclose(corr, cov / np.sqrt((var_x + 0.5) * (var_y + 0.5)))


def test_a_huge_value_does_not_spoil_later_windows() -> None:
    values = np.ones((40, 3))
    values[0] = 1e16
    assert np.array_equal(run(fe.rolling_sum(x, 5), x=values)[1:], np.full((35, 3), 5.0))


def test_weighted_window() -> None:
    weights = [0.1, 0.3, 0.6]
    expected = rolling(lambda a: np.dot(weights, a), 3, X)
    assert np.allclose(run(fe.rolling_weighted_sum(x, weights), x=X), expected)


@pytest.mark.parametrize("periods", [1, 3, 39])
def test_changes(periods: int) -> None:
    old, new = PRICES[:-periods], PRICES[periods:]
    assert np.allclose(run(fe.delta(x, periods), x=PRICES), new - old)
    assert np.allclose(run(fe.pct_change(x, periods), x=PRICES), new / old - 1)
    assert np.allclose(run(fe.log_returns(x, periods), x=PRICES), np.log(new / old), atol=1e-12)


@pytest.mark.parametrize("rows", [1, 2, 3, 8, 13, 40])
def test_cumulative(rows: int) -> None:
    node, values = init((rows, 3), seed=1, name="n"), X[:rows]
    assert np.allclose(run(fe.cumulative_sum(node), n=values), np.cumsum(values, axis=0))
    assert np.allclose(run(fe.cumulative_product(node), n=values), np.cumprod(values, axis=0))
    highest = np.maximum.accumulate(values, axis=0)
    assert np.allclose(run(fe.cumulative_maximum(node), n=values), highest)

    recursion = [values[0]]
    for row in values[1:]:
        recursion.append(0.8 * recursion[-1] + row)
    assert np.allclose(run(fe.decayed_sum(node, 0.8), n=values), recursion)

    averages = []
    for t in range(rows):
        weights = 0.5 ** (np.arange(t, -1, -1) / 7)
        averages.append(weights @ values[: t + 1] / weights.sum())
    assert np.allclose(run(fe.ewma(node, 7), n=values), averages)


def test_ewm_volatility() -> None:
    assert np.allclose(run(fe.ewm_volatility(x, 7), x=0.02 * np.sign(X)), 0.02)
    weights = 0.5 ** (np.arange(39, -1, -1) / 7)
    expected = np.sqrt(weights @ X**2 / weights.sum())
    assert np.allclose(run(fe.ewm_volatility(x, 7), x=X)[-1], expected)


def test_nothing_looks_ahead() -> None:
    """Changing the last row may only change the last row of any result."""
    changed = PRICES.copy()
    changed[-1] *= 3
    for node in (
        fe.delta(x, 2),
        fe.pct_change(x),
        fe.log_returns(x),
        fe.cumulative_sum(x),
        fe.cumulative_product(x / 100),
        fe.cumulative_maximum(x),
        fe.decayed_sum(x, 0.9),
        fe.ewma(x, 5),
        fe.rolling_mean(x, 6),
        fe.rolling_zscore(x, 6),
        fe.rolling_std(x, 6),
        fe.rolling_corr(x, x * x, 6),
        fe.rolling_beta(x, x * x, 6),
        fe.rolling_max(x, 6),
        fe.rolling_weighted_sum(x, [1, 2, 3]),
    ):
        before, after = run(node, x=PRICES), run(node, x=changed)
        assert np.array_equal(before[:-1], after[:-1])
        assert not np.array_equal(before[-1], after[-1])


def test_vectors_work_too() -> None:
    v = init(6, seed=1, name="v")
    assert run(fe.rolling_sum(v, 3), v=np.arange(6.0)).tolist() == [3, 6, 9, 12]
    assert run(fe.cumulative_sum(v), v=np.arange(6.0)).tolist() == [0, 1, 3, 6, 10, 15]
    assert np.allclose(run(fe.rolling_var(v, 3), v=np.arange(6.0)), 2 / 3)


@pytest.mark.parametrize("rows", [1, 2, 7, 64])
def test_time_index(rows: int) -> None:
    assert np.array_equal(run(fe.time_index(rows)), np.arange(rows)[:, None])


@pytest.mark.parametrize("rows", [1, 8, 40])
def test_fourier_matches_the_fft(rows: int) -> None:
    node = init((rows, 3), seed=1, name="n")
    document = Graph(list(fe.fourier(node)), dag_id="d").serialize()
    env = evaluate(document, {"n": X[:rows]})
    real, imaginary = (env[key] for key in document["outputs"])
    assert np.allclose(real + 1j * imaginary, np.fft.fft(X[:rows], axis=0), atol=1e-10)


ROLLING: list[Callable[[Node, Any], Node]] = [
    fe.delta,
    fe.pct_change,
    fe.log_returns,
    fe.rolling_sum,
    fe.rolling_mean,
    fe.rolling_var,
    fe.rolling_std,
    fe.rolling_zscore,
    fe.rolling_max,
    fe.rolling_min,
    lambda a, n: fe.rolling_cov(a, a, n),
    lambda a, n: fe.rolling_corr(a, a, n),
    lambda a, n: fe.rolling_beta(a, a, n),
]


@pytest.mark.parametrize("function", ROLLING)
def test_windows_must_be_usable(function: Callable[[Node, Any], Node]) -> None:
    for bad in (0, -1, True, 2.0, None):
        with pytest.raises(ValueError, match="positive number of rows"):
            function(x, bad)
    with pytest.raises(ShapeMismatchError, match="rows"):
        function(x, 41)
    with pytest.raises(DimensionalityError, match="history"):
        function(init((), seed=1), 1)


@pytest.mark.parametrize("epsilon", [0.0, -1e-12, float("nan"), float("inf")])
def test_epsilon_must_guard(epsilon: float) -> None:
    calls: list[Callable[[], Node]] = [
        lambda: fe.rolling_std(x, 5, epsilon=epsilon),
        lambda: fe.rolling_zscore(x, 5, epsilon=epsilon),
        lambda: fe.rolling_corr(x, y, 5, epsilon=epsilon),
        lambda: fe.rolling_beta(x, y, 5, epsilon=epsilon),
        lambda: fe.corr(x, y, epsilon=epsilon),
        lambda: fe.zscore(x, epsilon=epsilon),
        lambda: fe.dollar_neutral_weights(x, epsilon=epsilon),
        lambda: fe.correlation(x, epsilon=epsilon),
        lambda: fe.sharpe_ratio(x, epsilon=epsilon),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="epsilon"):
            call()


def test_other_misuse() -> None:
    with pytest.raises(ShapeMismatchError):
        fe.rolling_corr(x, y[:39], 5)
    with pytest.raises(ValueError, match="decay"):
        fe.decayed_sum(x, 1.1)
    for half_life in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="half_life"):
            fe.ewma(x, half_life)
    with pytest.raises(ValueError, match="positive number of rows"):
        fe.rolling_weighted_sum(x, [])
    with pytest.raises(DimensionalityError):
        fe.cumulative_sum(init((), seed=1))
    with pytest.raises(DimensionalityError):
        fe.fourier(init(8, seed=1))
