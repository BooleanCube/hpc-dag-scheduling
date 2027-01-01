"""Tests for operators, indexing, names and labels: how expressions turn into nodes and edges."""

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy_engine import added, run

from frontend import (
    DimensionalityError,
    Node,
    ShapeMismatchError,
    composite,
    init,
    label,
    rolling_mean,
)

A = np.arange(12.0).reshape(3, 4) + 1
B = np.full((3, 4), 2.0)
a = init((3, 4), seed=1, name="a")
b = init((3, 4), seed=2, name="b")
loose: Any = a  # For deliberate misuse that mypy would refuse.


def test_operations_record_their_operands_as_edges() -> None:
    c = a @ b.T
    d = c + c
    assert c.inputs[0] is a
    assert c.inputs[1].inputs == (b,)
    assert d.inputs == (c, c)


@pytest.mark.parametrize(
    ("node", "nodes", "expected"),
    [
        (a + b, 1, A + B),
        (a - b, 2, A - B),
        (a * b, 1, A * B),
        (a / b, 1, A / B),
        (a @ b.T, 2, A @ B.T),
        (-a, 1, -A),
        (a * 3, 1, A * 3),
        (3 * a, 1, A * 3),
        (a / 4, 1, A / 4),
        (a % 5, 1, A % 5),
        (a + 1, 3, A + 1),
        (1 + a, 3, A + 1),
        (a - 1, 3, A - 1),
        (1 - a, 4, 1 - A),
        (1 / a, 3, 1 / A),
        (a + 0, 3, A),
        (a**1, 0, A),
        (a**2, 1, A**2),
        (a**7, 4, A**7),
        (a**8, 3, A**8),
        (a.T, 1, A.T),
        (a[1:3], 1, A[1:3]),
        (a[1:], 1, A[1:]),
        (a[-1:], 1, A[-1:]),
        (a[:-1], 1, A[:-1]),
        (a[:, 1:2], 1, A[:, 1:2]),
        (a[:2, -3:-1], 2, A[:2, -3:-1]),
        (a[:], 0, A),
        (a[0:3], 1, A),
    ],
)
def test_value_and_number_of_nodes(node: Node, nodes: int, expected: Any) -> None:
    assert added(node, a, b) == nodes
    assert np.allclose(run(node, a=A, b=B), expected, rtol=1e-12)


def test_power_of_zero_is_ones_and_forgets_the_operand() -> None:
    node = a**0
    assert node.inputs == ()
    assert np.array_equal(run(node), np.ones((3, 4)))
    assert (init(2, seed=1, dtype="float32") ** 0).dtype == "float32"


@pytest.mark.parametrize("exponent", [2, 3, 15, 16, 100, 1000, 1024])
def test_power_takes_few_multiplications(exponent: int) -> None:
    assert added(a**exponent, a) == exponent.bit_length() + exponent.bit_count() - 2
    values = np.linspace(0.99, 1.01, 12).reshape(3, 4)
    assert np.allclose(run(a**exponent, a=values), values**exponent, rtol=1e-12)


@pytest.mark.parametrize(
    "call",
    [
        lambda: loose + "1",
        lambda: loose + True,
        lambda: loose - None,
        lambda: None - loose,
        lambda: loose * True,
        lambda: loose * [1],
        lambda: loose / "2",
        lambda: "2" / loose,
        lambda: loose % b,
        lambda: loose % True,
        lambda: 5 % loose,
        lambda: loose**0.5,
        lambda: loose**True,
        lambda: loose**b,
        lambda: loose @ 2,
        lambda: 2 @ loose,
        lambda: loose[0],
        lambda: loose[0:2, 1],
        lambda: loose[::2],
        lambda: loose[[0, 1]],
        lambda: list(loose),
        lambda: loose + A,
        lambda: A + loose,
    ],
)
def test_operands_that_make_no_sense(call: Callable[[], Any]) -> None:
    with pytest.raises(TypeError):
        call()


def test_other_mistakes() -> None:
    with pytest.raises(ZeroDivisionError):
        a / 0
    with pytest.raises(ValueError, match="finite"):
        a * float("nan")
    with pytest.raises(ValueError, match="non-negative"):
        a**-1
    with pytest.raises(DimensionalityError):
        a[:, :, 0:1]
    with pytest.raises(DimensionalityError):
        a[:, :, :]
    for empty_or_outside in (slice(2, 2), slice(0), slice(0, 4), slice(-4, 2), slice(5, None)):
        with pytest.raises(ShapeMismatchError):
            a[empty_or_outside]


def test_equal_operations_are_still_different_nodes() -> None:
    assert a + b != a + b
    assert added([a + b, a + b], a, b) == 2


def test_names() -> None:
    node = a + b
    assert node.name is None
    assert node.named("total") is node
    assert node.named("total").name == "total"
    with pytest.raises(ValueError, match="already named"):
        node.named("other")
    for bad in ("", "1st", "has space", "x" * 65, "new\nline", "end\n"):
        with pytest.raises(ValueError, match="name must match"):
            (a + b).named(bad)


def test_repr_shows_what_an_error_message_needs() -> None:
    assert repr(a) == "<a (3, 4) float64>"
    assert repr(a + b).startswith("<add_")


def test_labels_nest_and_end_with_the_block() -> None:
    with label("signal"):
        inside = rolling_mean(a, 2)
        with label("deep"):
            deeper = a + b
    assert inside.label == "signal/rolling_mean"
    assert inside.inputs[0].label == "signal/rolling_mean/rolling_sum"
    assert deeper.label == "signal/deep"
    assert (a + b).label is None


def test_label_is_removed_after_an_error() -> None:
    with pytest.raises(ShapeMismatchError), label("broken"):
        a + b.T
    assert (a + b).label is None


def test_labels_are_cut_to_the_schema_limit_and_never_empty() -> None:
    with label("x" * 100), label("y" * 100):
        assert len((a + b).label or "") == 128
    with pytest.raises(ValueError, match="empty"), label(""):
        pass


def test_your_own_composite() -> None:
    @composite
    def spread(x: Node, y: Node) -> Node:
        """Subtract."""
        return x - y

    node = spread(a, b)
    assert node.label == "spread"
    assert (spread.__name__, spread.__doc__) == ("spread", "Subtract.")
    assert copy.copy(node).inputs == node.inputs
