"""Numeric tests for totals, means and order statistics."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy_engine import added, run

import frontend as fe
from frontend import DimensionalityError, ShapeMismatchError, init

X = np.random.default_rng(1).standard_normal((9, 4)) + 100
V = np.random.default_rng(2).standard_normal(11)
x = init((9, 4), seed=1, name="x")
v = init(11, seed=2, name="v")
cube = init((2, 2, 2), seed=3)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    ("function", "reference"),
    [
        (fe.total, np.sum),
        (fe.mean, np.mean),
        (fe.variance, np.var),
        (fe.std, np.std),
        (fe.largest, np.max),
        (fe.smallest, np.min),
        (fe.median, np.median),
    ],
)
def test_along_an_axis(
    function: Callable[..., Any], reference: Callable[..., Any], axis: int
) -> None:
    expected = reference(X, axis=axis, keepdims=True)
    assert np.allclose(run(function(x, axis), x=X), expected, rtol=1e-12)


def test_everything_gives_a_scalar() -> None:
    assert run(fe.total(x), x=X) == pytest.approx(X.sum())
    assert run(fe.mean(x), x=X) == pytest.approx(X.mean())
    assert run(fe.total(v), v=V) == pytest.approx(V.sum())
    assert run(fe.mean(v, axis=0), v=V) == pytest.approx(V.mean())
    assert fe.total(v).shape == fe.total(x).shape == ()
    assert added(fe.total(v), v) == 2


def test_expand_and_center() -> None:
    row, column = fe.mean(x, axis=0), fe.mean(x, axis=1)
    assert np.allclose(run(fe.expand(row, 6, axis=0), x=X), np.tile(X.mean(0), (6, 1)))
    assert np.allclose(run(fe.expand(column, 6, axis=1), x=X), np.tile(X.mean(1), (6, 1)).T)
    assert np.allclose(run(fe.center(x, 1), x=X), X - X.mean(1, keepdims=True))


@pytest.mark.parametrize("q", [0, 0.01, 0.25, 1 / 3, 0.5, 0.99, 1])
@pytest.mark.parametrize("length", [1, 2, 5, 101, 128])
def test_quantile_matches_numpy(q: float, length: int) -> None:
    values = np.random.default_rng(length).standard_normal(length)
    node = init(length, seed=1, name="n")
    got = run(fe.quantile(node, q), n=values)
    assert np.allclose(got, [np.quantile(values, q)], rtol=1e-12, atol=1e-15)
    presorted = fe.quantile(node, q, is_sorted=True)
    assert np.array_equal(run(presorted, n=np.sort(values)), got)
    assert added(presorted, node) == 5


@pytest.mark.parametrize("count", [1, 2, 3, 8, 13])
def test_sum_tree_is_balanced(count: int) -> None:
    parts = [init(2, seed=i) for i in range(count)]
    node = fe.sum_tree(parts)
    assert added(node, *parts) == count - 1
    depth, level = 0, {node}
    while level := {operand for item in level for operand in item.inputs}:
        depth += 1
    assert depth == int(np.ceil(np.log2(count)))


@pytest.mark.parametrize(
    "call",
    [
        lambda: fe.total(cube),
        lambda: fe.total(x, axis=2),
        lambda: fe.total(v, axis=1),
        lambda: fe.total(init((), seed=1)),
        lambda: fe.mean(cube, axis=0),
        lambda: fe.center(v, axis=0),
        lambda: fe.variance(v, axis=0),
        lambda: fe.expand(x, 3, axis=0),
        lambda: fe.expand(v, 3, axis=0),
        lambda: fe.largest(x, axis=2),
        lambda: fe.quantile(x, 0.5, axis=2),
        lambda: fe.quantile(x, 0.5, axis=-1, is_sorted=True),
    ],
)
def test_axes_that_do_not_exist(call: Callable[[], Any]) -> None:
    with pytest.raises(DimensionalityError):
        call()


def test_other_misuse() -> None:
    with pytest.raises(ValueError, match="at least one"):
        fe.sum_tree([])
    with pytest.raises(ShapeMismatchError):
        fe.sum_tree([x, v])
    for q in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="between 0 and 1"):
            fe.quantile(v, q)
