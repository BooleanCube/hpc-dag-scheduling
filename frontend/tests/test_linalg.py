"""Numeric tests for the linear algebra composites, against ``numpy.linalg``."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy_engine import added, evaluate, run

import frontend as fe
from frontend import DimensionalityError, Graph, ShapeMismatchError, init

RNG = np.random.default_rng(3)
X, Y = RNG.standard_normal((30, 4)), RNG.standard_normal((30, 2))
A = X.T @ X / 30 + 0.1 * np.eye(4)
W = RNG.uniform(0.5, 2, (30, 1))
x, y, w = init((30, 4), seed=1, name="x"), init((30, 2), seed=2, name="y"), init((30, 1), seed=3)
w.named("w")
raw = init((4, 4), seed=4, name="a")
a = raw * 1  # A raw random input is refused by cholesky.
VALUES = {"x": X, "y": Y, "a": A, "w": W}


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        (fe.gram(x), X.T @ X),
        (fe.solve_spd(a, x.T), np.linalg.solve(A, X.T)),
        (fe.inverse_spd(a), np.linalg.inv(A)),
        (fe.diagonal(a), np.diag(A)[:, None]),
        (fe.diagonal_matrix(w), np.diag(W[:, 0])),
        (fe.trace(a), np.trace(A)),
        (fe.norm(x), np.linalg.norm(X)),
        (fe.log_det_spd(a), np.linalg.slogdet(A)[1]),
        (fe.regress(x, y), np.linalg.lstsq(X, Y, rcond=None)[0]),
        (fe.regress(x, y, penalty=3), np.linalg.solve(X.T @ X + 3 * np.eye(4), X.T @ Y)),
        (fe.regress(x, y, weights=w), np.linalg.solve(X.T @ (W * X), X.T @ (W * Y))),
    ],
)
def test_matches_numpy(node: fe.Node, expected: Any) -> None:
    assert np.allclose(run(node, **VALUES), expected, rtol=1e-10, atol=1e-12)


def test_vectors() -> None:
    v = init(30, seed=5, name="v")
    values = RNG.standard_normal(30)
    assert run(fe.norm(v), v=values) == pytest.approx(np.linalg.norm(values))
    got = run(fe.regress(x, v), x=X, v=values)
    assert np.allclose(got, np.linalg.lstsq(X, values, rcond=None)[0])


@pytest.mark.parametrize("exponent", [0, 1, 2, 5, 16, 64])
def test_matpow(exponent: int) -> None:
    node = fe.matpow(raw, exponent)
    small = A / 3
    assert np.allclose(run(node, a=small), np.linalg.matrix_power(small, exponent), rtol=1e-10)
    if exponent:
        assert added(node, raw) == exponent.bit_length() + exponent.bit_count() - 2
    else:
        assert node.inputs == ()


def test_qr() -> None:
    q, r = fe.qr(x)
    document = Graph([q, r, q @ r], dag_id="d").serialize()
    env = evaluate(document, {"x": X})
    got_q, got_r, product = (env[key] for key in document["outputs"])
    assert np.allclose(got_q.T @ got_q, np.eye(4), atol=1e-12)
    assert np.allclose(got_r, np.triu(got_r))
    assert np.allclose(product, X)


def test_leading_eigenvectors() -> None:
    values, vectors = np.linalg.eigh(np.diag([9.0, 4.0, 1.0, 0.1]) + 0.05)
    matrix = vectors @ np.diag(values) @ vectors.T
    got = run(fe.leading_eigenvectors(raw, 2, seed=7, iterations=25), a=matrix)
    expected = vectors[:, ::-1][:, :2]
    # Eigenvectors have no fixed sign, so compare the planes they span and the values they give.
    assert np.allclose(got @ got.T, expected @ expected.T, atol=1e-8)
    assert np.allclose(np.diag(got.T @ matrix @ got), values[::-1][:2], rtol=1e-8)


@pytest.mark.parametrize(
    ("error", "call"),
    [
        (DimensionalityError, lambda: fe.matpow(w[:, :1] @ w.T @ init(30, seed=1), 2)),
        (ShapeMismatchError, lambda: fe.matpow(x, 2)),
        (ShapeMismatchError, lambda: fe.inverse_spd(x)),
        (ShapeMismatchError, lambda: fe.diagonal(x)),
        (ShapeMismatchError, lambda: fe.trace(x)),
        (ShapeMismatchError, lambda: fe.leading_eigenvectors(x, 2, seed=1)),
        (ShapeMismatchError, lambda: fe.leading_eigenvectors(a, 5, seed=1)),
        (ShapeMismatchError, lambda: fe.qr(x.T)),
        (ShapeMismatchError, lambda: fe.solve_spd(a, x)),
        (ShapeMismatchError, lambda: fe.regress(x, x.T)),
        (DimensionalityError, lambda: fe.regress(init(4, seed=1), x)),
        (DimensionalityError, lambda: fe.regress(x, y, weights=x)),
        (DimensionalityError, lambda: fe.gram(init(4, seed=1))),
        (DimensionalityError, lambda: fe.diagonal_matrix(x)),
        (DimensionalityError, lambda: fe.diagonal_matrix(init((), seed=1))),
        (ValueError, lambda: fe.solve_spd(raw, x.T)),
        (ValueError, lambda: fe.regress(x, y, penalty=-1)),
        (ValueError, lambda: fe.matpow(a, -1)),
        (ValueError, lambda: fe.matpow(a, 2.0)),  # type: ignore[arg-type]
        (ValueError, lambda: fe.matpow(a, False)),
        (ValueError, lambda: fe.leading_eigenvectors(a, 2, seed=1, iterations=0)),
        (ValueError, lambda: fe.leading_eigenvectors(a, 2, seed=1, iterations=True)),
        (ValueError, lambda: fe.leading_eigenvectors(a, 2, seed=1, iterations=2.5)),  # type: ignore[arg-type]
    ],
)
def test_misuse(error: type[Exception], call: Callable[[], Any]) -> None:
    with pytest.raises(error):
        call()
