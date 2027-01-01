"""Numeric tests for the panel, portfolio, pricing and block functions."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy_engine import evaluate, run

import frontend as fe
from frontend import DimensionalityError, Graph, ShapeMismatchError, init
from frontend.dtypes import DTYPES, DType

RNG = np.random.default_rng(8)
S, F = RNG.standard_normal((12, 30)), RNG.standard_normal((12, 30))
E = RNG.standard_normal((30, 3))
R = 0.02 * RNG.standard_normal((60, 5)) + 0.001
s, f = init((12, 30), seed=1, name="s"), init((12, 30), seed=2, name="f")
e, r = init((30, 3), seed=3, name="e"), init((60, 5), seed=4, name="r")
COV = np.cov(R.T, bias=True)


# ------------------------------------------------------------------------------------------------
# Panels
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1])
def test_zscore(axis: int) -> None:
    expected = (S - S.mean(axis, keepdims=True)) / S.std(axis, keepdims=True)
    assert np.allclose(run(fe.zscore(s, axis=axis), s=S), expected, atol=1e-9)
    assert np.allclose(run(fe.zscore(s, axis=axis), s=np.ones_like(S)), 0, atol=1e-6)


def test_winsorize() -> None:
    low, high = (np.quantile(S, q, axis=1, keepdims=True) for q in (0.1, 0.9))
    assert np.allclose(run(fe.winsorize(s, 0.1), s=S), np.clip(S, low, high))
    for tail in (-0.1, 0.5):
        with pytest.raises(ValueError, match="tail"):
            fe.winsorize(s, tail)


def test_winsorize_copes_with_a_wild_outlier() -> None:
    wild = S.copy()
    wild[:, 0] = 1e20
    low, high = (np.quantile(wild, q, axis=1, keepdims=True) for q in (0.1, 0.9))
    assert np.allclose(run(fe.winsorize(s, 0.1), s=wild), np.clip(wild, low, high))


def test_neutralize_leaves_nothing_to_explain() -> None:
    got = run(fe.neutralize(s, e), s=S, e=E)
    assert np.allclose(got @ E, 0, atol=1e-7)
    assert np.allclose(got, S - S @ E @ np.linalg.inv(E.T @ E) @ E.T, atol=1e-7)


def test_dollar_neutral_weights() -> None:
    weights = run(fe.dollar_neutral_weights(s), s=S)
    assert np.allclose(weights.sum(1), 0, atol=1e-12)
    assert np.allclose(abs(weights).sum(1), 1)


def test_corr_and_information_coefficient() -> None:
    by_column = [np.corrcoef(S[:, i], F[:, i])[0, 1] for i in range(30)]
    by_row = [np.corrcoef(S[t], F[t])[0, 1] for t in range(12)]
    assert np.allclose(run(fe.corr(s, f), s=S, f=F), [by_column])
    assert np.allclose(run(fe.corr(s, f, axis=1), s=S, f=F)[:, 0], by_row)
    ranks_s, ranks_f = (v.argsort(1).argsort(1) for v in (S, F))
    expected = [np.corrcoef(ranks_s[t], ranks_f[t])[0, 1] for t in range(12)]
    got = run(fe.information_coefficient(s, f), s=S, f=F)
    assert np.allclose(got[:, 0], expected)
    with pytest.raises(ShapeMismatchError):
        fe.corr(s, f.T)


def test_information_coefficient_ignores_the_order_of_tied_assets() -> None:
    buckets = np.round(S)  # a signal with many equal values
    order = RNG.permutation(30)
    ic = fe.information_coefficient(s, f)
    assert np.allclose(run(ic, s=buckets, f=F), run(ic, s=buckets[:, order], f=F[:, order]))
    assert np.allclose(run(ic, s=np.ones_like(S), f=F), 0)


# ------------------------------------------------------------------------------------------------
# Portfolios
# ------------------------------------------------------------------------------------------------


def test_covariance_and_correlation() -> None:
    assert np.allclose(run(fe.covariance(r), r=R), COV, rtol=1e-10)
    got = run(fe.correlation(r, epsilon=1e-18), r=R)
    assert np.allclose(got, np.corrcoef(R.T))
    shrunk = run(fe.shrink(fe.covariance(r), 0.25), r=R)
    assert np.allclose(shrunk, 0.75 * COV + 0.25 * np.diag(np.diag(COV)))


def test_weights() -> None:
    cov, forecast = fe.covariance(r), init((5, 1), seed=5, name="m")
    m = RNG.standard_normal((5, 1))
    raw = np.linalg.solve(COV, np.ones((5, 1)))
    assert np.allclose(run(fe.minimum_variance_weights(cov), r=R), raw / raw.sum())
    got = run(fe.mean_variance_weights(cov, forecast, risk_aversion=4), r=R, m=m)
    assert np.allclose(got, np.linalg.solve(COV, m) / 4)
    volatility = run(fe.portfolio_volatility(forecast, cov), r=R, m=m)
    assert np.allclose(volatility, np.std(R @ m))


def test_performance() -> None:
    expected = R.mean(0) / R.std(0) * math.sqrt(252)
    assert np.allclose(run(fe.sharpe_ratio(r, epsilon=1e-18), r=R), [expected])
    wealth = np.cumprod(1 + R, axis=0)
    expected = wealth / np.maximum(np.maximum.accumulate(wealth, axis=0), 1) - 1
    assert np.allclose(run(fe.drawdown(r), r=R), expected, atol=1e-12)
    assert np.allclose(run(fe.max_drawdown(r), r=R), [expected.min(0)], atol=1e-12)
    first_day_loss = init((3, 1), seed=8, name="loss")
    worst = run(fe.max_drawdown(first_day_loss), loss=np.array([[-0.5], [0.1], [0.1]]))
    assert np.allclose(worst, -0.5)


def test_tail_risk() -> None:
    profits, p = RNG.standard_normal(1000), init(1000, seed=6, name="p")
    assert np.allclose(run(fe.value_at_risk(p), p=profits), [-np.quantile(profits, 0.01)])
    worst = np.sort(profits)[:50]
    assert np.allclose(run(fe.expected_shortfall(p, 0.95), p=profits), [-worst.mean()])
    few = init(10, seed=7, name="q")
    assert np.allclose(run(fe.expected_shortfall(few), q=profits[:10]), [-profits[:10].min()])


# ------------------------------------------------------------------------------------------------
# Pricing
# ------------------------------------------------------------------------------------------------


def cdf(value: float) -> float:
    return math.erfc(-value / math.sqrt(2)) / 2


def test_black_scholes() -> None:
    spot = np.array([80.0, 95, 100, 105, 150])
    strike = np.array([100.0, 100, 100, 90, 100])
    vol = np.array([0.2, 0.1, 0.4, 0.3, 0.15])
    nodes = [init(5, seed=i, name=name) for i, name in enumerate("abc")]
    values = {"a": spot, "b": strike, "c": vol}
    rate, t = 0.03, 0.5
    d1 = (np.log(spot / strike) + (rate + vol**2 / 2) * t) / (vol * math.sqrt(t))
    delta = np.array([cdf(d) for d in d1])
    second = np.array([cdf(d) for d in d1 - vol * math.sqrt(t)])
    call = spot * delta - strike * math.exp(-rate * t) * second
    put = call - spot + strike * math.exp(-rate * t)
    vega = spot * np.exp(-(d1**2) / 2) / math.sqrt(2 * math.pi) * math.sqrt(t)
    terms: dict[str, Any] = {"rate": rate, "maturity": t}
    assert np.allclose(run(fe.black_scholes(*nodes, **terms), **values), call, atol=3e-5)
    puts = fe.black_scholes(*nodes, rate=rate, maturity=t, kind="put")
    assert np.allclose(run(puts, **values), put, atol=3e-5)
    assert np.allclose(run(fe.black_scholes_delta(*nodes, **terms), **values), delta, atol=1e-7)
    assert np.allclose(run(fe.black_scholes_vega(*nodes, **terms), **values), vega)


def test_simulated_prices() -> None:
    shocks = RNG.standard_normal((16, 7))
    node = fe.simulate_prices(
        initial=100, drift=0.05, volatility=0.2, maturity=2, steps=16, paths=7, seed=11
    )
    document = Graph([node], dag_id="d").serialize()
    (source,) = (n["id"] for n in document["nodes"] if n.get("seed") == 11)
    got = evaluate(document, {source: shocks})[document["outputs"][0]]
    expected, price = [], np.full(7, 100.0)
    for row in shocks:
        price = price * np.exp((0.05 - 0.02) / 8 + 0.2 * math.sqrt(1 / 8) * row)
        expected.append(price)
    assert np.allclose(got, expected)


def test_correlated_normals_have_the_covariance_asked_for() -> None:
    cov = np.array([[1.0, 0.8], [0.8, 2.0]])
    draws = run(fe.correlated_normals(init((2, 2), seed=1, name="c") * 1, 200_000, seed=3), c=cov)
    assert np.allclose(np.cov(draws.T), cov, atol=0.03)


# ------------------------------------------------------------------------------------------------
# Blocks
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("length", "parts"), [(10, 1), (10, 3), (10, 10), (7, 2)])
def test_split_range(length: int, parts: int) -> None:
    ranges = fe.split_range(length, parts)
    assert [i for start, stop in ranges for i in range(start, stop)] == list(range(length))
    sizes = [stop - start for start, stop in ranges]
    assert len(sizes) == parts
    assert max(sizes) - min(sizes) <= 1


def test_split_and_reblock_rearrange_without_changing() -> None:
    rows = fe.split(s, 4)
    assert np.array_equal(run(fe.concat(rows), s=S), S)
    columns = fe.reblock(rows, fe.split_range(30, 3), axis=1)
    assert [block.shape for block in columns] == [(12, 10)] * 3
    assert np.array_equal(run(columns[1], s=S), S[:, 10:20])
    back = fe.reblock(columns, fe.split_range(12, 2), axis=0)
    assert np.array_equal(run(back[1], s=S), S[6:])


@pytest.mark.parametrize(
    ("error", "call"),
    [
        (ValueError, lambda: fe.split_range(3, 4)),
        (ValueError, lambda: fe.split_range(3, 0)),
        (ValueError, lambda: fe.split(s, 13)),
        (DimensionalityError, lambda: fe.split(s, 1, axis=2)),
        (DimensionalityError, lambda: fe.split(s, 2, axis=-1)),
        (DimensionalityError, lambda: fe.split(init((), seed=1), 2)),
        (DimensionalityError, lambda: fe.reblock([init((2, 2, 2), seed=1)] * 2, [(0, 1)], axis=1)),
        (ValueError, lambda: fe.reblock([s], [(0, 1)], axis=1)),
        (ShapeMismatchError, lambda: fe.reblock([s, s], [(0, 31)], axis=1)),
        (DimensionalityError, lambda: fe.value_at_risk(s)),
        (DimensionalityError, lambda: fe.expected_shortfall(s)),
        (ValueError, lambda: fe.value_at_risk(s[:, :1] @ init(1, seed=1), 1)),
        (DimensionalityError, lambda: fe.portfolio_volatility(init(5, seed=1), fe.covariance(r))),
        (ValueError, lambda: fe.shrink(fe.covariance(r), 1.5)),
        (ShapeMismatchError, lambda: fe.neutralize(s, r)),
        (DimensionalityError, lambda: fe.neutralize(s, init(30, seed=1))),
        (DimensionalityError, lambda: fe.shrink(init((), seed=1), 0.1)),
        (DimensionalityError, lambda: fe.minimum_variance_weights(init((), seed=1))),
        (DimensionalityError, lambda: fe.zscore(init(5, seed=1))),
        (DimensionalityError, lambda: fe.zscore(s, axis=2)),
        (DimensionalityError, lambda: fe.corr(init(5, seed=1), init(5, seed=2))),
        (TypeError, lambda: fe.corr(s, s, axis=None)),  # type: ignore[arg-type]
        (TypeError, lambda: fe.zscore(s, axis=True)),
        (ValueError, lambda: fe.black_scholes(s, s, s, rate=0, maturity=0)),
        (ValueError, lambda: fe.black_scholes(s, s, s, rate=0, maturity=1, kind="x")),  # type: ignore[arg-type]
    ],
)
def test_misuse(error: type[Exception], call: Callable[[], Any]) -> None:
    with pytest.raises(error):
        call()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e6])
def test_neutralize_ignores_units_and_redundant_exposures(scale: float, dtype: DType) -> None:
    signal = init(S.shape, seed=1, dtype=dtype, name="s")
    exposures = init((30, 3), seed=2, dtype=dtype, name="e")
    values = np.hstack([E[:, :2], E[:, :1]]) * scale  # the last column repeats the first
    got = run(fe.neutralize(signal, exposures), s=S, e=values)
    kept = E[:, :2]
    expected = S - S @ kept @ np.linalg.inv(kept.T @ kept) @ kept.T
    assert np.allclose(got, expected, atol=1e-6 if dtype == "float64" else 1e-2)


def test_shrink_at_its_limits() -> None:
    cov = np.cov(R.T)
    c = init(cov.shape, seed=1, name="c")
    assert np.allclose(run(fe.shrink(c, 0), c=cov), cov)
    assert np.allclose(run(fe.shrink(c, 1), c=cov), np.diag(np.diag(cov)))


def test_expected_shortfall_rounds_the_number_of_cases() -> None:
    profits = np.arange(17.0)
    p = init(17, seed=1, name="p")
    assert np.allclose(run(fe.expected_shortfall(p, 0.9), p=profits), -0.5)  # 1.7 cases, so 2
