"""Tests that hold for every composite: size, labels, dtype, conformance and finite results.

``CATALOGUE`` lists each public composite with the number of nodes its docstring promises, on inputs
``x`` and ``y`` of 40 rows by 5 columns. A new composite fails here until it is added.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy_engine import added, evaluate

import frontend as fe
from frontend import Graph, Node
from frontend.dtypes import DType

ROWS, ASSETS = 40, 5
DOUBLINGS = 6  # ceil(log2(40))
WINDOW = 20
R = 3 * 4 + 2 * 2 - 1  # rolling_sum over 20 = 16 + 4 rows: 4 doublings, 2 pieces


class Inputs:
    """The inputs that the catalogue's functions choose from."""

    def __init__(self, dtype: DType = "float64") -> None:
        self.x = fe.init((ROWS, ASSETS), seed=1, dtype=dtype, name="x")
        self.y = fe.init((ROWS, ASSETS), seed=2, dtype=dtype, name="y")
        self.vector = fe.init(50, seed=3, dtype=dtype, name="vector")
        self.column = fe.init((ASSETS, 1), seed=4, dtype=dtype, name="column")
        self.returns = (fe.init((ROWS, ASSETS), seed=5, dtype=dtype, name="r") * 0.02).named("ret")
        self.condition = fe.ones((ROWS, ASSETS), dtype=dtype).named("condition")
        self.cov = (
            fe.init((ASSETS, ASSETS), seed=6, dtype=dtype, name="c") * 0.01
            + fe.eye(ASSETS, dtype=dtype)
        ).named("cov")

    def all(self) -> list[Node]:
        """Return every input."""
        return list(vars(self).values())


CATALOGUE: dict[str, tuple[Callable[[Inputs], Any], int]] = {
    "constant": (lambda i: fe.constant(2.0, 3, dtype=i.x.dtype), 2),
    # Elementwise
    "absolute": (lambda i: fe.absolute(i.x), 2),
    "sign": (lambda i: fe.sign(i.x), 6),
    "maximum": (lambda i: fe.maximum(i.x, i.y), 7),
    "minimum": (lambda i: fe.minimum(i.x, i.y), 8),
    "clip": (lambda i: fe.clip(i.x, 0.2, 0.8), 21),
    "greater": (lambda i: fe.greater(i.x, i.y), 11),
    "where": (lambda i: fe.where(i.condition, i.x, i.y), 4),
    "floor": (lambda i: fe.floor(i.x), 3),
    "maclaurin": (lambda i: fe.maclaurin("sin", i.x, 8), 23),
    "exp": (lambda i: fe.exp(i.x), 41),
    "log": (lambda i: fe.log(i.x), 33),
    "power": (lambda i: fe.power(i.x, 0.3), 75),
    "sin": (lambda i: fe.sin(i.x), 45),
    "cos": (lambda i: fe.cos(i.x), 45),
    "sinh": (lambda i: fe.sinh(i.x), 47),
    "cosh": (lambda i: fe.cosh(i.x), 46),
    "sigmoid": (lambda i: fe.sigmoid(i.x), 69),
    "tanh": (lambda i: fe.tanh(i.x), 74),
    "normal_pdf": (lambda i: fe.normal_pdf(i.x), 65),
    "normal_cdf": (lambda i: fe.normal_cdf(i.x), 108),
    "powmod": (lambda i: fe.powmod(i.x, 12, 97), 9),
    # Reductions
    "sum_tree": (lambda i: fe.sum_tree([i.x, i.y, i.returns]), 2),
    "total": (lambda i: fe.total(i.x), 4),
    "mean": (lambda i: fe.mean(i.x, axis=0), 3),
    "expand": (lambda i: fe.expand(i.column, 3, axis=1), 2),
    "center": (lambda i: fe.center(i.x, axis=0), 7),
    "variance": (lambda i: fe.variance(i.x, axis=0), 11),
    "std": (lambda i: fe.std(i.x, axis=1), 12),
    "largest": (lambda i: fe.largest(i.x), 2),
    "smallest": (lambda i: fe.smallest(i.x), 2),
    "quantile": (lambda i: fe.quantile(i.x, 0.3), 6),
    "median": (lambda i: fe.median(i.x), 6),
    # Linear algebra
    "gram": (lambda i: fe.gram(i.x), 2),
    "matpow": (lambda i: fe.matpow(i.cov, 64), 6),
    "solve_spd": (lambda i: fe.solve_spd(i.cov, i.column), 3),
    "inverse_spd": (lambda i: fe.inverse_spd(i.cov), 4),
    "diagonal": (lambda i: fe.diagonal(i.cov), 4),
    "diagonal_matrix": (lambda i: fe.diagonal_matrix(i.column), 4),
    "trace": (lambda i: fe.trace(i.cov), 6),
    "norm": (lambda i: fe.norm(i.x), 6),
    "log_det_spd": (lambda i: fe.log_det_spd(i.cov), 43),
    "regress": (lambda i: fe.regress(i.x, i.y), 9),
    "qr": (lambda i: fe.qr(i.x), 6),
    "leading_eigenvectors": (
        lambda i: fe.leading_eigenvectors(i.cov, 2, seed=9, iterations=4),
        6 * 4 + 6,
    ),
    # Time series
    "delta": (lambda i: fe.delta(i.x), 4),
    "pct_change": (lambda i: fe.pct_change(i.x), 6),
    "log_returns": (lambda i: fe.log_returns(i.x), 37),
    "cumulative_sum": (lambda i: fe.cumulative_sum(i.x), 5 * DOUBLINGS),
    "cumulative_product": (lambda i: fe.cumulative_product(i.x), 5 * DOUBLINGS),
    "cumulative_maximum": (lambda i: fe.cumulative_maximum(i.x), 11 * DOUBLINGS),
    "decayed_sum": (lambda i: fe.decayed_sum(i.x, 0.9), 6 * DOUBLINGS),
    "ewma": (lambda i: fe.ewma(i.x, 5), 12 * DOUBLINGS + 2),
    "ewm_volatility": (lambda i: fe.ewm_volatility(i.x, 5), 12 * DOUBLINGS + 4),
    "rolling_sum": (lambda i: fe.rolling_sum(i.x, WINDOW), R),
    "rolling_mean": (lambda i: fe.rolling_mean(i.x, WINDOW), R + 1),
    "rolling_cov": (lambda i: fe.rolling_cov(i.x, i.y, WINDOW), 3 * R + 17),
    "rolling_var": (lambda i: fe.rolling_var(i.x, WINDOW), 2 * R + 13),
    "rolling_std": (lambda i: fe.rolling_std(i.x, WINDOW), 2 * R + 17),
    "rolling_zscore": (lambda i: fe.rolling_zscore(i.x, WINDOW), 2 * R + 21),
    "rolling_corr": (lambda i: fe.rolling_corr(i.x, i.y, WINDOW), 5 * R + 41),
    "rolling_beta": (lambda i: fe.rolling_beta(i.x, i.y, WINDOW), 4 * R + 28),
    "rolling_max": (lambda i: fe.rolling_max(i.x, WINDOW), 9 * 5),
    "rolling_min": (lambda i: fe.rolling_min(i.x, WINDOW), 10 * 5),
    "rolling_weighted_sum": (lambda i: fe.rolling_weighted_sum(i.x, [1, 2, 3]), 8),
    "time_index": (lambda i: fe.time_index(ROWS, dtype=i.x.dtype), 5 * DOUBLINGS + 4),
    "fourier": (lambda i: fe.fourier(i.x), 5 * DOUBLINGS + 100),
    # Panels
    "zscore": (lambda i: fe.zscore(i.x), 18),
    "winsorize": (lambda i: fe.winsorize(i.x, 0.1), 30),
    "neutralize": (lambda i: fe.neutralize(i.x, i.column), 24),
    "dollar_neutral_weights": (lambda i: fe.dollar_neutral_weights(i.x), 17),
    "corr": (lambda i: fe.corr(i.x, i.y), 36),
    "information_coefficient": (lambda i: fe.information_coefficient(i.x, i.y), 38),
    # Portfolios
    "covariance": (lambda i: fe.covariance(i.x), 10),
    "correlation": (lambda i: fe.correlation(i.x), 21),
    "shrink": (lambda i: fe.shrink(i.cov, 0.2), 5),
    "minimum_variance_weights": (lambda i: fe.minimum_variance_weights(i.cov), 9),
    "mean_variance_weights": (lambda i: fe.mean_variance_weights(i.cov, i.column), 4),
    "portfolio_volatility": (lambda i: fe.portfolio_volatility(i.column, i.cov), 4),
    "sharpe_ratio": (lambda i: fe.sharpe_ratio(i.returns), 17),
    "drawdown": (lambda i: fe.drawdown(i.returns), 16 * DOUBLINGS + 17),
    "max_drawdown": (lambda i: fe.max_drawdown(i.returns), 16 * DOUBLINGS + 19),
    "value_at_risk": (lambda i: fe.value_at_risk(i.vector, 0.9), 7),
    "expected_shortfall": (lambda i: fe.expected_shortfall(i.vector, 0.9), 5),
    # Pricing
    "black_scholes": (lambda i: fe.black_scholes(i.x, i.y, i.x, rate=0.1, maturity=1), 267),
    "black_scholes_delta": (
        lambda i: fe.black_scholes_delta(i.x, i.y, i.x, rate=0.1, maturity=1),
        151,
    ),
    "black_scholes_vega": (
        lambda i: fe.black_scholes_vega(i.x, i.y, i.x, rate=0.1, maturity=1),
        110,
    ),
    "simulate_prices": (
        lambda i: fe.simulate_prices(
            initial=100, drift=0.1, volatility=0.2, maturity=1, steps=40, paths=3, seed=8
        ),
        5 * DOUBLINGS + 47,
    ),
    "correlated_normals": (lambda i: fe.correlated_normals(i.cov, 9, seed=8), 4),
    # Blocks
    "split": (lambda i: fe.split(i.x, 4), 4),
    "reblock": (lambda i: fe.reblock([i.x, i.y], [(0, 2), (2, 5)], axis=1), 6),
}


def outputs_of(result: Any) -> list[Node]:
    return [result] if isinstance(result, Node) else list(result)


def test_the_catalogue_is_complete() -> None:
    composites = {
        name for name in fe.__all__ if hasattr(getattr(fe, name), "__wrapped__") and name != "label"
    }
    assert composites == set(CATALOGUE)


def test_everything_public_exists_once() -> None:
    assert len(fe.__all__) == len(set(fe.__all__))
    assert all(hasattr(fe, name) for name in fe.__all__)


@pytest.mark.parametrize("name", CATALOGUE)
def test_node_count_label_and_conformance(
    name: str, assert_conforms: Callable[[dict[str, Any]], None]
) -> None:
    build, count = CATALOGUE[name]
    inputs = Inputs()
    outputs = outputs_of(build(inputs))
    assert added(outputs, *inputs.all()) == count
    graph = Graph(outputs, dag_id="d")
    assert_conforms(graph.serialize())
    for node in set(graph.nodes()) - set(Graph(inputs.all(), dag_id="d").nodes()):
        assert (node.label or "").split("/")[0] == name


@pytest.mark.parametrize("name", CATALOGUE)
def test_results_are_finite(name: str) -> None:
    document = Graph(outputs_of(CATALOGUE[name][0](Inputs())), dag_id="d").serialize()
    assert all(np.isfinite(value).all() for value in evaluate(document).values())


@pytest.mark.parametrize("name", [name for name in CATALOGUE if name != "simulate_prices"])
def test_float32_stays_float32(name: str) -> None:
    outputs = outputs_of(CATALOGUE[name][0](Inputs("float32")))
    assert {node.dtype for node in Graph(outputs, dag_id="d").nodes()} == {"float32"}


@pytest.mark.parametrize(
    ("build", "count"),
    [
        (lambda i: fe.maximum(i.x, 2), 10),
        (lambda i: fe.minimum(i.x, 2), 11),
        (lambda i: fe.greater(i.x, 2), 12),
        (lambda i: fe.total(i.vector), 2),
        (lambda i: fe.total(i.x, axis=1), 2),
        (lambda i: fe.norm(i.vector), 4),
        (lambda i: fe.regress(i.x, i.y, weights=i.returns[:, :1]), 13),
        (lambda i: fe.maclaurin("exp", i.x, 9), 25),
        (lambda i: fe.black_scholes(i.x, i.y, i.x, rate=0.1, maturity=1, kind="put"), 269),
    ],
)
def test_node_counts_that_depend_on_the_arguments(
    build: Callable[[Inputs], Node], count: int
) -> None:
    inputs = Inputs()
    assert added(build(inputs), *inputs.all()) == count
