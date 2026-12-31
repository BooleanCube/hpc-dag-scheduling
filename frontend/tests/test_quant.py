"""Tests for the quant composites: exact node counts, labels, rejections, and NumPy agreement."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from test_numeric_expansion import run

import frontend
from frontend import (
    Graph,
    InitNode,
    Node,
    corr,
    delta,
    gram,
    quantile,
    rolling_corr,
    rolling_mean,
    rolling_sum,
    rolling_var,
    solve_spd,
    sum_tree,
)
from frontend.dtypes import Shape
from frontend.exceptions import DimensionalityError, ShapeMismatchError

Array = npt.NDArray[Any]
WINDOWS = [1, 2, 3, 5, 7, 10, 16, 20, 31]

RNG = np.random.default_rng(42)
X = RNG.standard_normal((40, 3))
Y = 0.5 * X + RNG.standard_normal((40, 3))
VALUES = {"x": X, "y": Y}


def panel(name: str = "x", shape: Shape = (40, 3)) -> InitNode:
    """Build a named panel input."""
    return InitNode(shape, seed=1, distribution="normal", name=name)


def emitted(output: Node, *inputs: Node) -> int:
    """Count the nodes a composite emitted, discounting its inputs."""
    return len(Graph([output], dag_id="count").nodes()) - len(inputs)


def rolling_nodes(window: int) -> int:
    """Return the documented node count of ``rolling_sum``."""
    return 3 * int(math.log2(window)) + 2 * window.bit_count() - 1


def windows_of(values: Array, window: int) -> Array:
    """Stack every full window, giving shape ``(T - window + 1, columns, window)``."""
    return np.lib.stride_tricks.sliding_window_view(values, window, axis=0)


class TestNodeCounts:
    @pytest.mark.parametrize("window", WINDOWS)
    def test_rolling_family(self, window: int) -> None:
        x, y = panel(), panel("y")
        r = rolling_nodes(window)
        assert emitted(rolling_sum(x, window), x) == r
        assert emitted(rolling_mean(x, window), x) == r + 1
        assert emitted(rolling_var(x, window), x) == 2 * r + 6
        assert emitted(rolling_corr(x, y, window), x, y) == 5 * r + 21

    def test_fixed_size_composites(self) -> None:
        x = panel()
        a, b = panel("a", (3, 3)) * 1.0, panel("b", (3, 2))
        u, v = panel("u", (9, 1)), panel("v", (9, 1))
        w = panel("w", (9,))
        assert emitted(gram(x), x) == 2
        assert emitted(solve_spd(a, b), a, a.inputs[0], b) == 3
        assert emitted(delta(x, 4), x) == 4
        assert emitted(corr(u, v), u, v) == 26
        assert emitted(quantile(w, 0.3), w) == 6
        assert emitted(quantile(w, 0.0), w) == 6
        assert emitted(quantile(w, 0.3, assume_sorted=True), w) == 5

    @pytest.mark.parametrize("count", [1, 2, 3, 8, 13])
    def test_sum_tree(self, count: int) -> None:
        terms: list[Node] = [panel(f"t{i}") for i in range(count)]
        assert emitted(sum_tree(terms), *terms) == count - 1

    def test_sum_tree_needs_a_term(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            sum_tree([])


class TestShapesAndHygiene:
    def test_shapes(self) -> None:
        x = panel()
        assert gram(x).output_shape == (3, 3)
        assert rolling_sum(x, 40).output_shape == (1, 3)
        assert rolling_var(x, 5).output_shape == (36, 3)
        assert rolling_corr(x, x, 5).output_shape == (36, 3)
        assert delta(x, 39).output_shape == (1, 3)
        assert corr(panel("u", (9, 1)), panel("v", (9, 1))).output_shape == (1, 1)
        assert quantile(panel("w", (9,)), 1).output_shape == (1,)

    @pytest.mark.parametrize(
        "build",
        [
            lambda: gram(panel(), label_prefix="p"),
            lambda: solve_spd(gram(panel(), label_prefix="p"), panel("b", (3,)), label_prefix="p"),
            lambda: rolling_corr(panel(), panel("y"), 7, label_prefix="p"),
            lambda: rolling_var(panel(), 7, label_prefix="p"),
            lambda: delta(panel(), 2, label_prefix="p"),
            lambda: corr(panel("u", (9, 1)), panel("v", (9, 1)), label_prefix="p"),
            lambda: quantile(panel("w", (9,)), 0.5, label_prefix="p"),
        ],
    )
    def test_every_node_is_labelled_and_conforms(
        self, build: Callable[[], Node], assert_conforms: Callable[[dict[str, Any]], None]
    ) -> None:
        document = Graph([build()], dag_id="labels").serialize()
        assert_conforms(document)
        for node in document["nodes"]:
            if node["id"] not in {"x", "y", "b", "u", "v", "w"}:
                assert node["label"].split("/")[0] == "p"

    def test_float32_is_preserved(self) -> None:
        x = InitNode((9, 1), seed=1, dtype="float32")
        assert rolling_corr(x, x, 3).dtype == "float32"
        assert corr(x, x).dtype == "float32"

    def test_public_names(self) -> None:
        from frontend import quant

        assert {*quant.__all__, "sum_tree"} <= set(frontend.__all__)


class TestNumerics:
    @pytest.mark.parametrize("window", WINDOWS)
    def test_rolling_family(self, window: int) -> None:
        x, y = panel(), panel("y")
        wx, wy = windows_of(X, window), windows_of(Y, window)
        assert np.allclose(
            run(rolling_sum(x, window), VALUES), wx.sum(axis=-1), rtol=1e-10, atol=1e-12
        )
        assert np.allclose(
            run(rolling_mean(x, window), VALUES), wx.mean(axis=-1), rtol=1e-10, atol=1e-12
        )
        assert np.allclose(
            run(rolling_var(x, window), VALUES), wx.var(axis=-1), rtol=1e-10, atol=1e-12
        )
        dx = wx - wx.mean(axis=-1, keepdims=True)
        dy = wy - wy.mean(axis=-1, keepdims=True)
        got = run(rolling_corr(x, y, window), VALUES)
        if window == 1:
            assert np.allclose(got, 0.0, atol=1e-6)
            return
        norm = np.sqrt((dx**2).sum(axis=-1) * (dy**2).sum(axis=-1))
        assert np.allclose(got, (dx * dy).sum(axis=-1) / norm, rtol=0, atol=1e-6)

    def test_rolling_sum_does_not_drift(self) -> None:
        """A huge early value must not pollute later windows, as it would in a running sum."""
        values = np.ones((40, 1))
        values[0] = 1e16
        got = run(rolling_sum(panel(shape=(40, 1)), 5), {"x": values})
        assert np.array_equal(got[1:], np.full((35, 1), 5.0))

    def test_rolling_sum_works_on_vectors(self) -> None:
        got = run(rolling_sum(panel(shape=(6,)), 3), {"x": np.arange(6.0)})
        assert np.array_equal(got, [3.0, 6.0, 9.0, 12.0])

    def test_constant_series_correlate_to_zero(self) -> None:
        flat = {"x": np.ones((40, 3)), "y": Y}
        got = run(rolling_corr(panel(), panel("y"), 5), flat)
        assert np.all(np.isfinite(got))
        assert np.allclose(got, 0.0, atol=1e-6)

    @pytest.mark.parametrize("periods", [1, 3, 39])
    def test_delta(self, periods: int) -> None:
        assert np.array_equal(run(delta(panel(), periods), VALUES), X[periods:] - X[:-periods])

    def test_gram(self) -> None:
        assert np.array_equal(run(gram(panel()), VALUES), X.T @ X)

    @pytest.mark.parametrize("b_shape", [(3,), (3, 2)])
    def test_solve_spd(self, b_shape: Shape) -> None:
        b = RNG.standard_normal(b_shape)
        node = solve_spd(gram(panel()), panel("b", b_shape))
        assert np.allclose(run(node, {**VALUES, "b": b}), np.linalg.solve(X.T @ X, b), rtol=1e-10)

    def test_corr(self) -> None:
        u, v = X[:, :1], Y[:, :1]
        node = corr(panel("u", (40, 1)), panel("v", (40, 1)))
        got = run(node, {"u": u, "v": v})
        assert np.allclose(got, np.corrcoef(u[:, 0], v[:, 0])[0, 1], rtol=1e-10)

    @pytest.mark.parametrize("q", [0, 0.01, 0.25, 1 / 3, 0.5, 0.99, 1])
    @pytest.mark.parametrize("n", [1, 2, 5, 101, 128])
    def test_quantile_matches_numpy(self, q: float, n: int) -> None:
        values = RNG.standard_normal(n)
        got = run(quantile(panel("w", (n,)), q), {"w": values})
        assert np.allclose(got, np.quantile(values, q), rtol=1e-12, atol=1e-15)
        presorted = run(quantile(panel("w", (n,)), q, assume_sorted=True), {"w": np.sort(values)})
        assert np.array_equal(presorted, got)


class TestRejections:
    @pytest.mark.parametrize("bad", [0, -1, True, 2.0, None])
    def test_windows_and_periods(self, bad: Any) -> None:
        x = panel()
        for call in (rolling_sum, rolling_mean, rolling_var, delta):
            with pytest.raises(ValueError, match="int >= 1"):
                call(x, bad)
        with pytest.raises(ValueError, match="int >= 1"):
            rolling_corr(x, x, bad)

    def test_windows_longer_than_the_panel(self) -> None:
        x = panel()
        for call in (rolling_sum, rolling_mean, rolling_var):
            with pytest.raises(ShapeMismatchError, match="41 rows"):
                call(x, 41)
        with pytest.raises(ShapeMismatchError, match="rolling_corr"):
            rolling_corr(x, x, 41)
        with pytest.raises(ShapeMismatchError, match="41 rows"):
            delta(x, 40)

    def test_rank_zero_has_no_time_axis(self) -> None:
        scalar = InitNode((), seed=1)
        with pytest.raises(DimensionalityError):
            rolling_sum(scalar, 1)
        with pytest.raises(DimensionalityError):
            delta(scalar, 1)

    @pytest.mark.parametrize("eps", [0.0, -1e-12, float("nan"), float("inf")])
    def test_eps_must_guard(self, eps: float) -> None:
        with pytest.raises(ValueError, match="eps"):
            rolling_corr(panel(), panel("y"), 5, eps)
        with pytest.raises(ValueError, match="eps"):
            corr(panel("u", (9, 1)), panel("v", (9, 1)), eps)

    def test_mismatched_operands(self) -> None:
        with pytest.raises(ShapeMismatchError):
            rolling_corr(panel(), panel("y", (40, 2)), 5)
        with pytest.raises(ShapeMismatchError):
            corr(panel("u", (9, 1)), panel("v", (8, 1)))
        with pytest.raises(ShapeMismatchError):
            corr(panel("u", (9, 2)), panel("v", (9, 2)))
        with pytest.raises(DimensionalityError):
            corr(panel("u", (9,)), panel("v", (9,)))
        with pytest.raises(DimensionalityError):
            gram(panel("u", (9,)))
        with pytest.raises(ValueError, match="positive-definite"):
            solve_spd(panel("a", (3, 3)), panel("b", (3,)))

    @pytest.mark.parametrize("q", [-0.1, 1.1, float("nan")])
    def test_quantile_range(self, q: float) -> None:
        with pytest.raises(ValueError, match="q must be"):
            quantile(panel("w", (9,)), q)

    def test_quantile_needs_a_vector(self) -> None:
        with pytest.raises(DimensionalityError):
            quantile(panel(), 0.5)
