"""Tests for ``init`` and the constants: what is accepted, what is refused, what is sent."""

from typing import Any

import numpy as np
import pytest
from numpy_engine import added, run

from frontend import DagBuildError, UninitializedNodeError, constant, eye, init, ones, zeros


@pytest.mark.parametrize(
    ("shape", "expected"),
    [((), ()), (5, (5,)), ((5,), (5,)), ([4, 3], (4, 3)), ((1,) * 8, (1,) * 8)],
)
def test_scalars_vectors_and_matrices(shape: Any, expected: tuple[int, ...]) -> None:
    node = init(shape, seed=1)
    assert node.shape == expected
    assert node.inputs == ()
    assert node.fields == {"seed": 1, "shape": list(expected), "distribution": "uniform"}
    assert node.dtype == "float64"
    assert node.est_flops == np.prod(expected)


@pytest.mark.parametrize("seed", [0, 2**64 - 1])
def test_seed_limits(seed: int) -> None:
    assert init(2, seed=seed).fields["seed"] == seed


@pytest.mark.parametrize("seed", [None, -1, 2**64, 1.0, "1", True, False])
def test_bad_seeds(seed: Any) -> None:
    with pytest.raises(UninitializedNodeError, match="seed"):
        init(2, seed=seed)


@pytest.mark.parametrize(
    "shape", [None, 0, (0,), (3, -1), (2.0,), 2.5, (True, 2), True, ("3",), "33", (1,) * 9]
)
def test_bad_shapes(shape: Any) -> None:
    with pytest.raises(UninitializedNodeError):
        init(shape, seed=1)


def test_missing_shape_is_reported_before_missing_seed() -> None:
    with pytest.raises(UninitializedNodeError, match="shape"):
        init()


def test_unknown_distribution_or_dtype_is_a_plain_value_error() -> None:
    for bad in ({"distribution": "cauchy"}, {"dtype": "int64"}):
        with pytest.raises(ValueError, match="must be one of") as caught:
            init(2, seed=1, **bad)  # type: ignore[arg-type]
        assert not isinstance(caught.value, DagBuildError)


@pytest.mark.parametrize("shape", [(), 3, (3, 4), (2, 2, 2)])
def test_eye_must_be_a_square_matrix(shape: Any) -> None:
    with pytest.raises(UninitializedNodeError, match="eye"):
        init(shape, seed=0, distribution="eye")


def test_constants_need_no_seed() -> None:
    assert zeros((2, 3)).fields == {"seed": 0, "shape": [2, 3], "distribution": "zeros"}
    assert ones(4, dtype="float32").dtype == "float32"
    assert np.array_equal(run(eye(3)), np.eye(3))
    assert np.array_equal(run(constant(2.5, (2, 2))), np.full((2, 2), 2.5))
    assert run(constant(-1)) == -1
    assert added(constant(2.5, 3)) == 2


def test_name_becomes_the_id() -> None:
    assert init(2, seed=1, name="prices").name == "prices"
