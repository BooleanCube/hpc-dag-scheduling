"""Numeric tests for the elementwise composites, against NumPy and the standard library."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy_engine import added, run

import frontend as fe
from frontend import Node, ShapeMismatchError, init
from frontend.dtypes import DType

GRID = np.concatenate([np.linspace(-9.9, 9.9, 200), [0.0, -0.0, 1.0, -1.0, 1e-9, -1e-9]])
x = init(len(GRID), seed=1, name="x")
y = init(len(GRID), seed=2, name="y")
OTHER = np.roll(GRID, 7)


def close(node: Node, expected: Any, *, rtol: float = 0, atol: float = 0, at: Any = GRID) -> None:
    assert np.allclose(run(node, x=at, y=OTHER), expected, rtol=rtol, atol=atol)


def test_comparisons() -> None:
    close(fe.absolute(x), abs(GRID))
    close(fe.sign(x), np.sign(GRID))
    close(fe.maximum(x, y), np.maximum(GRID, OTHER), atol=1e-14)
    close(fe.minimum(x, y), np.minimum(GRID, OTHER), atol=1e-14)
    close(fe.maximum(x, 0.5), np.maximum(GRID, 0.5), atol=1e-14)
    close(fe.minimum(x, 0.5), np.minimum(GRID, 0.5), atol=1e-14)
    close(fe.clip(x, -2, 3), np.clip(GRID, -2, 3))
    close(fe.greater(x, y), GRID > OTHER)
    close(fe.greater(x, 0), GRID > 0)
    close(fe.greater(x, x), 0)
    close(fe.where(fe.greater(x, 0), x, y), np.where(GRID > 0, GRID, OTHER), atol=1e-14)
    close(fe.floor(x), np.floor(GRID), atol=1e-14)


def test_sign_is_exact_for_float32() -> None:
    narrow = init(5, seed=1, name="n", dtype="float32")
    values = np.array([-3.0, -1e-9, 0.0, 1e-9, 1e6])
    assert np.array_equal(run(fe.sign(narrow), n=values), [-1, -1, 0, 1, 1])


def test_exponential_and_logarithm() -> None:
    close(fe.exp(x), np.exp(GRID), rtol=1e-13)
    for size, error in ((30.0, 1e-10), (64.0, 1e-6)):
        far = np.linspace(-size, size, len(GRID))
        close(fe.exp(x), np.exp(far), rtol=error, at=far)
    positive = np.logspace(-12, 12, len(GRID))
    close(fe.log(x), np.log(positive), atol=1e-12, at=positive)
    close(fe.power(x, -1.5), positive**-1.5, rtol=1e-8, at=positive)


def test_trigonometry_at_any_angle() -> None:
    far = np.linspace(-1000, 1000, len(GRID))
    for angles in (GRID, far):
        close(fe.sin(x), np.sin(angles), atol=1e-12, at=angles)
        close(fe.cos(x), np.cos(angles), atol=1e-12, at=angles)
    close(fe.sinh(x), np.sinh(GRID), rtol=1e-13, atol=1e-13)
    close(fe.cosh(x), np.cosh(GRID), rtol=1e-13)


def test_functions_that_level_off_accept_any_size() -> None:
    far = np.linspace(-1e6, 1e6, len(GRID))
    for values in (GRID, far):
        close(fe.tanh(x), np.tanh(values), atol=1e-13, at=values)
        cdf = [math.erfc(-value / math.sqrt(2)) / 2 for value in values]
        close(fe.normal_cdf(x), cdf, atol=1e-7, at=values)
        pdf = np.exp(-(values**2) / 2) / math.sqrt(2 * math.pi)
        close(fe.normal_pdf(x), pdf, atol=1e-14, at=values)
        with np.errstate(over="ignore"):
            close(fe.sigmoid(x), 1 / (1 + np.exp(-values)), atol=1e-13, at=values)


@pytest.mark.parametrize(("dtype", "largest"), [("float64", 1e150), ("float32", 1e18)])
def test_limits_are_exact_however_large_the_input(dtype: DType, largest: float) -> None:
    sizes = np.logspace(1, math.log10(largest), 9)
    values = np.concatenate([-sizes, [-1.0, -0.3, 0.0, 0.3, 1.0], sizes]).astype(dtype)
    node = init(len(values), seed=1, name="n", dtype=dtype)
    low, high = np.asarray([-0.7, 0.9], dtype=dtype)
    assert np.array_equal(run(fe.clip(node, -0.7, 0.9), n=values), np.clip(values, low, high))
    far = np.sign(values[abs(values) > 100])
    for function, expected in (
        (fe.tanh, far),
        (fe.sigmoid, far > 0),
        (fe.normal_cdf, far > 0),
        (fe.normal_pdf, 0 * far),
    ):
        assert np.allclose(run(function(node), n=values)[abs(values) > 100], expected, atol=3e-5)


def test_float32_keeps_about_five_digits() -> None:
    """The reference values are exact, so this pins what the docstrings say about float32."""
    narrow = init(len(GRID), seed=1, name="x", dtype="float32")
    values = GRID.astype(np.float32).astype(np.float64)
    close(fe.exp(narrow), np.exp(values), rtol=3e-5, at=values)
    close(fe.sin(narrow), np.sin(values), atol=5e-6, at=values)
    close(fe.tanh(narrow), np.tanh(values), atol=3e-5, at=values)
    positive = np.logspace(-6, 6, len(GRID)).astype(np.float32).astype(np.float64)
    close(fe.log(narrow), np.log(positive), atol=5e-5, at=positive)


def test_scalars_and_cubes_work_too() -> None:
    for shape in ((), (2, 3, 4)):
        values = np.full(shape, 0.5)
        node = init(shape, seed=1, name="n")
        assert np.allclose(run(fe.exp(node), n=values), np.exp(values))
        assert np.allclose(run(fe.clip(node, 0, 0.2), n=values), 0.2)


@pytest.mark.parametrize("function", [fe.exp, fe.sin, fe.cos, fe.log, fe.sinh, fe.floor])
def test_plain_numbers_are_refused(function: Callable[[Any], Any]) -> None:
    with pytest.raises(TypeError, match="nodes"):
        function(0.5)


SERIES: list[tuple[Any, Callable[[Any], Any], int, int]] = [
    ("sin", np.sin, 1, 2),
    ("cos", np.cos, 0, 2),
    ("sinh", np.sinh, 1, 2),
    ("cosh", np.cosh, 0, 2),
    ("exp", np.exp, 0, 1),
]


@pytest.mark.parametrize(("function", "reference", "first", "step"), SERIES)
@pytest.mark.parametrize("terms", [1, 2, 3, 4, 8, 14])
def test_maclaurin(
    function: Any, reference: Callable[[Any], Any], first: int, step: int, terms: int
) -> None:
    values = np.linspace(-1, 1, len(GRID))
    node = fe.maclaurin(function, x, terms)
    # The error is about the first term left out; doubling it covers the rest of the series.
    omitted = first + step * terms
    error = 2 * abs(values).max() ** omitted / math.factorial(omitted)
    close(node, reference(values), atol=max(error, 1e-14), at=values)
    if terms > 1:
        assert added(node, x) == 3 * terms - (2 if function == "exp" else 1)
    else:
        assert added(node, x) == (1 if first else 2)


@pytest.mark.parametrize("terms", [0, -1, True, 2.0, None, 1000])
def test_maclaurin_terms_must_be_usable(terms: Any) -> None:
    with pytest.raises(ValueError, match="terms"):
        fe.maclaurin("sin", x, terms)


@pytest.mark.parametrize(("function", "most"), [("sin", 85), ("cos", 86), ("exp", 171)])
def test_maclaurin_stops_where_factorials_overflow(function: Any, most: int) -> None:
    fe.maclaurin(function, x, most)
    with pytest.raises(ValueError, match="factorial"):
        fe.maclaurin(function, x, most + 1)


@pytest.mark.parametrize("exponent", [0, 1, 2, 5, 13, 257, 1024])
@pytest.mark.parametrize("modulus", [1, 2, 97, 10_007, 94_906_266])
def test_powmod_is_exact(exponent: int, modulus: int) -> None:
    bases = [-12345, -1, 0, 1, 2, 96, 10_006, 94_906_265]
    node = fe.powmod(init(len(bases), seed=1, name="b"), exponent, modulus)
    assert run(node, b=bases).tolist() == [pow(base, exponent, modulus) for base in bases]


def test_powmod_is_exact_for_float32() -> None:
    node = fe.powmod(init(3, seed=1, name="b", dtype="float32"), 1023, 4097)
    assert run(node, b=[2, 3, 4096]).tolist() == [pow(b, 1023, 4097) for b in (2, 3, 4096)]


def test_powmod_refuses_what_it_cannot_do_exactly() -> None:
    narrow = init(3, seed=1, dtype="float32")
    for operand, modulus in ((x, 94_906_267), (narrow, 4098), (x, 0), (x, -5), (x, 2.5)):
        with pytest.raises(ValueError, match="modulus"):
            fe.powmod(operand, 3, modulus)  # type: ignore[arg-type]
    unusable: list[Any] = [math.nan, math.inf, True, "7"]
    for bad in unusable:
        with pytest.raises(ValueError, match="modulus"):
            fe.powmod(x, 3, bad)
    for exponent in (-1, 1.5, True):
        with pytest.raises(ValueError, match="exponent"):
            fe.powmod(x, exponent, 7)  # type: ignore[arg-type]


def test_other_misuse() -> None:
    with pytest.raises(ValueError, match="low"):
        fe.clip(x, 1, 1)
    with pytest.raises(ValueError, match="function"):
        fe.maclaurin("tan", x, 3)  # type: ignore[arg-type]
    with pytest.raises(ShapeMismatchError):
        fe.maximum(x, init(3, seed=1))
