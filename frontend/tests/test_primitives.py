"""Tests for the 16 primitives: result, document, cost, and every way to misuse them."""

import math
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy_engine import run

from frontend import (
    DagBuildError,
    DimensionalityError,
    Node,
    ShapeMismatchError,
    UninitializedNodeError,
    cholesky,
    concat,
    cross_product,
    eye,
    init,
    ones,
    pct_rank,
    slice_axis,
    solve_triangular,
    sort,
    sqrt,
    zeros,
)
from frontend.dtypes import DType, Shape
from frontend.primitives import add, divide, dot_product, mod, multiply, scale, transpose

RNG = np.random.default_rng(5)
X, Y = RNG.standard_normal((6, 4)), RNG.standard_normal((6, 4))
SPD = X.T @ X + np.eye(4)
LOWER = np.linalg.cholesky(SPD)


def source(shape: Shape, name: str = "x", dtype: DType = "float64") -> Node:
    return init(shape, seed=1, dtype=dtype, name=name)


x, y = source((6, 4)), source((6, 4), "y")
spd = source((4, 4), "s") * 1  # A raw random input is refused by cholesky.
low = source((4, 4), "low")
one: Any = 1  # ``Any`` allows deliberate misuse that mypy would refuse.
half: Any = 0.5
text: Any = "2"
nothing: Any = None
S0, V, M, R, T3 = (source(shape) for shape in [(), (4,), (3, 4), (4, 4), (2, 2, 2)])


@pytest.mark.parametrize(
    ("node", "op", "fields", "flops", "expected"),
    [
        (add(x, y), "add", {}, 24, X + Y),
        (multiply(x, y), "multiply", {}, 24, X * Y),
        (divide(x, y), "divide", {}, 24, X / Y),
        (scale(x, 3), "scale", {"factor": 3.0}, 24, 3 * X),
        (mod(x, 0.5), "mod", {"modulus": 0.5}, 48, X - 0.5 * np.floor(X / 0.5)),
        (sqrt(x * x), "sqrt", {}, 24, abs(X)),
        (dot_product(x, y.T), "dot_product", {}, 2 * 36 * 4, X @ Y.T),
        (transpose(x), "transpose", {}, 24, X.T),
        (cholesky(spd), "cholesky", {}, 64 / 3, LOWER),
        (
            solve_triangular(low, x.T),
            "solve_triangular",
            {"transpose": False},
            4 * 24,
            np.linalg.inv(LOWER) @ X.T,
        ),
        (
            solve_triangular(low, x.T, transpose=True),
            "solve_triangular",
            {"transpose": True},
            4 * 24,
            np.linalg.inv(LOWER.T) @ X.T,
        ),
        (
            slice_axis(x, 1, 3, axis=1),
            "slice",
            {"axis": 1, "start": 1, "stop": 3},
            12,
            X[:, 1:3],
        ),
        (concat([x, y, x]), "concat", {"axis": 0}, 72, np.vstack([X, Y, X])),
        (concat([x, y], axis=1), "concat", {"axis": 1}, 48, np.hstack([X, Y])),
        (sort(x), "sort", {"axis": 0}, 24 * 3, np.sort(X, axis=0)),
        (sort(x, axis=1), "sort", {"axis": 1}, 24 * 2, np.sort(X, axis=1)),
    ],
)
def test_result_fields_and_cost(
    node: Node, op: str, fields: dict[str, Any], flops: float, expected: Any
) -> None:
    assert (node.op, node.fields) == (op, fields)
    assert node.shape == expected.shape
    assert node.est_flops == pytest.approx(flops)
    assert np.allclose(run(node, x=X, y=Y, s=SPD, low=LOWER), expected, rtol=1e-12)


@pytest.mark.parametrize("a", [(4,), (3, 4)])
@pytest.mark.parametrize("b", [(4,), (4, 5)])
def test_dot_product_of_vectors_and_matrices(a: Shape, b: Shape) -> None:
    node = source(a, "a") @ source(b, "b")
    left, right = RNG.standard_normal(a), RNG.standard_normal(b)
    assert np.allclose(run(node, a=left, b=right), left @ right)
    assert node.est_flops == 2 * math.prod(node.shape) * 4


def test_cross_product_order_matters() -> None:
    u, v = source((3,), "u"), source((3,), "v")
    e1, e2, e3 = np.eye(3)
    assert np.array_equal(run(cross_product(u, v), u=e1, v=e2), e3)
    assert np.array_equal(run(cross_product(v, u), u=e1, v=e2), -e3)
    assert cross_product(u, v).est_flops == 9


def test_mod_is_never_negative() -> None:
    values = np.array([-7.0, -0.5, 0.0, 7.0])
    assert np.array_equal(run(mod(source((4,)), 5), x=values), [3, 4.5, 0, 2])


def test_pct_rank_scales_ranks_and_keeps_ties_in_order() -> None:
    ranks = run(pct_rank(source((2, 3))), x=np.array([[30.0, 10, 20], [5, 5, 1]]))
    assert np.array_equal(ranks, [[1, 0, 0.5], [0.5, 1, 0]])


def test_solve_reads_only_the_lower_triangle() -> None:
    dirty = LOWER + np.triu(np.full((4, 4), 9.0), 1)
    solved = run(solve_triangular(low, source((4,), "b")), low=dirty, b=np.ones(4))
    assert np.allclose(LOWER @ solved, 1)


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 8, 9, 1000, 1024, 1025])
def test_sort_cost_uses_an_exact_logarithm(length: int) -> None:
    assert sort(source((length, 3))).est_flops == 3 * length * math.ceil(math.log2(length))


def test_costs_of_the_largest_shapes_stay_finite() -> None:
    huge = source((2**63 - 1, 2**63 - 1))
    product = huge @ huge
    for node in (huge, product, product + huge, product % 2, cholesky(product), sort(huge)):
        assert 0 < node.est_flops <= sys.float_info.max


WRONG_DIMENSIONS: list[Callable[[], Node]] = [
    lambda: V.T,
    lambda: T3.T,
    lambda: S0.T,
    lambda: S0 @ V,
    lambda: V @ S0,
    lambda: T3 @ V,
    lambda: T3 @ source((5,)),
    lambda: cross_product(M, V),
    lambda: cross_product(M, M),
    lambda: cross_product(S0, source((3,))),
    lambda: cross_product(source((2,)), source((2,))),
    lambda: cross_product(V, V),
    lambda: cholesky(V),
    lambda: cholesky(T3),
    lambda: solve_triangular(V, V),
    lambda: solve_triangular(R, S0),
    lambda: solve_triangular(R, source((4, 2, 2))),
    lambda: slice_axis(M, 0, 1, axis=2),
    lambda: slice_axis(M, 0, 1, axis=-1),
    lambda: slice_axis(S0, 0, 1),
    lambda: concat([M, M], axis=2),
    lambda: concat([M, M], axis=-1),
    lambda: concat([M, V]),
    lambda: concat([S0, S0]),
    lambda: sort(M, axis=2),
    lambda: sort(M, axis=-1),
    lambda: sort(S0),
    lambda: pct_rank(V),
    lambda: pct_rank(S0, axis=0),
]

WRONG_EXTENTS: list[Callable[[], Node]] = [
    lambda: source((2, 2)) + source((3, 3)),
    lambda: V + source((1,)),
    lambda: V + S0,
    lambda: V + source((4, 1)),
    lambda: M * M.T,
    lambda: M / source((3, 1)),
    lambda: M @ M,
    lambda: V @ source((3,)),
    lambda: cross_product(source((3,)), V),
    lambda: cholesky(M),
    lambda: solve_triangular(M, source((3,))),
    lambda: solve_triangular(R, source((3,))),
    lambda: solve_triangular(R, M),
    lambda: slice_axis(M, 2, 2),
    lambda: slice_axis(M, 2, 1),
    lambda: slice_axis(M, -1, 2),
    lambda: slice_axis(M, 0, 4),
    lambda: concat([M, R], axis=1),
    lambda: concat([M, M.T]),
    lambda: pct_rank(source((3, 1))),
]


@pytest.mark.parametrize("call", WRONG_DIMENSIONS)
def test_wrong_number_of_dimensions(call: Callable[[], Node]) -> None:
    with pytest.raises(DimensionalityError, match=r"got .*<x \("):
        call()


@pytest.mark.parametrize("call", WRONG_EXTENTS)
def test_extents_that_do_not_fit(call: Callable[[], Node]) -> None:
    with pytest.raises(ShapeMismatchError, match=r"got .*<"):
        call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: scale(M, True),
        lambda: scale(M, text),
        lambda: mod(M, nothing),
        lambda: mod(M, True),
        lambda: add(M, one),
        lambda: sqrt(one),
        lambda: dot_product(M, one),
        lambda: concat([M, one]),
        lambda: sort(M, axis=True),
        lambda: slice_axis(M, half, 1),
        lambda: slice_axis(M, 0, True),
        lambda: solve_triangular(R, V, transpose=one),
    ],
)
def test_wrong_types(call: Callable[[], Any]) -> None:
    with pytest.raises(TypeError):
        call()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_numbers_must_be_finite(bad: float) -> None:
    for call in (scale, mod):
        with pytest.raises(ValueError, match="finite") as caught:
            call(M, bad)
        assert not isinstance(caught.value, DagBuildError)


@pytest.mark.parametrize("bad", [0, -1, -0.5])
def test_modulus_must_be_positive(bad: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        mod(M, bad)


@pytest.mark.parametrize("parts", [[], [M]])
def test_concat_needs_two_parts(parts: list[Node]) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        concat(parts)


def test_dividing_by_a_zeros_input_is_refused() -> None:
    with pytest.raises(ZeroDivisionError):
        M / zeros((3, 4))
    assert (M / (zeros((3, 4)) + ones((3, 4)))).op == "divide"


@pytest.mark.parametrize("distribution", ["uniform", "normal", "zeros", "ones"])
def test_factoring_a_raw_input_is_refused(distribution: Any) -> None:
    with pytest.raises(ValueError, match="positive-definite"):
        cholesky(init((3, 3), seed=1, distribution=distribution))
    if distribution != "zeros":  # a single positive number has a square root
        assert cholesky(init((1, 1), seed=1, distribution=distribution)).shape == (1, 1)
    assert cholesky(eye(3)).shape == (3, 3)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_one_operand_keeps_its_dtype(dtype: DType) -> None:
    a = source((4, 4), dtype=dtype)
    for node in (a.T, sqrt(a), a * 2, a % 2, cholesky(a * 1), a[:2], sort(a), pct_rank(a)):
        assert node.dtype == dtype


def test_several_operands_widen_to_float64() -> None:
    a, b = source((3, 3), dtype="float32"), source((3, 3), "y")
    u, v = source((3,), dtype="float32"), source((3,), "v")
    for left, right in ((a, b), (b, a)):
        for node in (left + right, left * right, left / right, left @ right):
            assert node.dtype == "float64"
        assert solve_triangular(left, right).dtype == "float64"
        assert concat([left, left, right]).dtype == "float64"
    assert cross_product(u, v).dtype == "float64"
    assert (a + a).dtype == cross_product(u, u).dtype == concat([a, a]).dtype == "float32"


def test_certain_failures_are_refused_at_once() -> None:
    with pytest.raises(ValueError, match="positive-definite"):
        cholesky(init((1, 1), seed=0, distribution="zeros"))
    with pytest.raises(ZeroDivisionError, match="diagonal"):
        solve_triangular(init((3, 3), seed=0, distribution="zeros"), source((3,)))


def test_numbers_must_fit_the_dtype() -> None:
    wide, narrow = source((2,)), source((2,), dtype="float32")
    calls: list[Callable[[], Node]] = [
        lambda: wide * 10**400,
        lambda: wide % 10**400,
        lambda: wide + 10**400,
        lambda: wide / 10**400,
        lambda: narrow * 1e300,
        lambda: narrow % 1e300,
        lambda: narrow % 1e-50,
    ]
    for call in calls:
        with pytest.raises(ValueError, match="finite|positive|too large"):
            call()
    assert (wide * 1e300).fields == {"factor": 1e300}
    assert (wide % 1e-50).fields == {"modulus": 1e-50}
    assert (narrow * 0.1).fields == {"factor": 0.1}  # written in full, rounded by the engine


@pytest.mark.parametrize("zero", [0, 0.0, np.float64(0)])
def test_dividing_by_any_zero_is_an_error(zero: float) -> None:
    with pytest.raises(ZeroDivisionError):
        source((2,)) / zero


def test_extents_fit_the_engine() -> None:
    assert init(2**63 - 1, seed=1).shape == (2**63 - 1,)
    with pytest.raises(UninitializedNodeError, match="extents"):
        init(2**63, seed=1)
