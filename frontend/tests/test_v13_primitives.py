"""Tests for the nine v1.3.0 primitives and the ``eye`` distribution.

Each op is checked for its shape rule, dtype promotion, wire fields, ``est_flops``, schema
conformance, every build-time rejection, and numeric agreement with NumPy.

:class:`TestNewFieldsAreForbiddenElsewhere` is the one to keep honest: a field the schema allows on
the wrong op is a field the engine would silently ignore.
"""

import copy
import math
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from test_numeric_expansion import evaluate, run

from frontend import (
    CholeskyNode,
    ConcatNode,
    DivideNode,
    Graph,
    InitNode,
    Node,
    PctRankNode,
    SliceNode,
    SolveTriangularNode,
    SortNode,
    SqrtNode,
    TransposeNode,
    concat,
    matpow,
)
from frontend.dtypes import DType, Shape
from frontend.exceptions import (
    DagBuildError,
    DimensionalityError,
    ShapeMismatchError,
    UninitializedNodeError,
)
from frontend.shapes import flops_cholesky, flops_solve_triangular, flops_sort

Array = npt.NDArray[Any]
Conforms = Callable[[dict[str, Any]], None]


def source(shape: Shape, name: str = "x", dtype: DType = "float64", seed: int = 1) -> InitNode:
    """Build a named normal input."""
    return InitNode(shape, seed=seed, dtype=dtype, distribution="normal", name=name)


def spd(n: int, seed: int = 0) -> Array:
    """Build a well-conditioned symmetric positive-definite matrix."""
    x = np.random.default_rng(seed).standard_normal((3 * n, n))
    result: Array = x.T @ x / (3 * n) + 0.1 * np.eye(n)
    return result


def spd_node(n: int) -> Node:
    """Build the documented way to get a positive-definite operand."""
    x = source((2 * n, n), "panel")
    return x.T @ x + InitNode((n, n), seed=0, distribution="eye") * 0.1


def wire(node: Node) -> dict[str, Any]:
    """Serialize a graph over one node and return that node's document."""
    document = Graph([node], dag_id="one").serialize(include_timestamp=False)
    return next(n for n in document["nodes"] if n["id"] == document["outputs"][0])


SAMPLES: dict[str, Callable[[], Node]] = {
    "transpose": lambda: source((2, 5)).T,
    "divide": lambda: source((4, 3)) / source((4, 3), "y"),
    "sqrt": lambda: InitNode((4, 3), seed=1).sqrt(),
    "cholesky": lambda: spd_node(4).cholesky(),
    "solve_triangular": lambda: spd_node(4).cholesky().solve_triangular(source((4, 2), "b")),
    "slice": lambda: source((6, 5)).slice(1, 4, axis=1),
    "concat": lambda: concat([source((2, 5)), source((3, 5), "y")]),
    "sort": lambda: source((6, 5)).sort(axis=1),
    "pct_rank": lambda: source((6, 5)).pct_rank(),
}


class TestShapesFieldsAndCosts:
    @pytest.mark.parametrize(
        ("op", "shape", "fields", "flops"),
        [
            ("transpose", (5, 2), {}, 10),
            ("divide", (4, 3), {}, 12),
            ("sqrt", (4, 3), {}, 12),
            ("cholesky", (4, 4), {}, 64 / 3),
            ("solve_triangular", (4, 2), {"transpose": False}, 32),
            ("slice", (6, 3), {"axis": 1, "start": 1, "stop": 4}, 18),
            ("concat", (5, 5), {"axis": 0}, 25),
            ("sort", (6, 5), {"axis": 1}, 30 * 3),
            ("pct_rank", (6, 5), {"axis": 1}, 30 * 3),
        ],
    )
    def test_wire_form(self, op: str, shape: Shape, fields: dict[str, Any], flops: float) -> None:
        node = SAMPLES[op]()
        assert node.op == op
        assert node.output_shape == shape
        document = wire(node)
        common = {"id", "op", "output_shape", "dtype", "inputs", "hints"}
        assert {k: v for k, v in document.items() if k not in common} == fields
        assert document["hints"]["est_flops"] == pytest.approx(flops)

    @pytest.mark.parametrize("op", SAMPLES)
    def test_conforms_to_the_contract(self, op: str, assert_conforms: Conforms) -> None:
        assert_conforms(Graph([SAMPLES[op]()], dag_id=op.replace("_", "-")).serialize())

    @pytest.mark.parametrize("b", [(4,), (4, 1), (4, 7)])
    def test_solve_takes_the_shape_of_b(self, b: Shape) -> None:
        node = spd_node(4).cholesky().solve_triangular(source(b), transpose=True)
        assert node.output_shape == b
        assert wire(node)["transpose"] is True

    @pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 8, 9, 1000, 1024, 1025])
    def test_sort_cost_uses_an_exact_ceil_log2(self, length: int) -> None:
        assert flops_sort((length, 3), 0) == length * 3 * math.ceil(math.log2(length))

    def test_costs_saturate_instead_of_overflowing(self) -> None:
        huge = (10**200, 10**200)
        assert flops_cholesky(huge) == pytest.approx(sys.float_info.max / 3)
        assert flops_solve_triangular(huge, huge) == sys.float_info.max
        assert flops_sort(huge, 0) == sys.float_info.max

    def test_sort_handles_any_rank(self) -> None:
        assert source((2, 3, 4)).sort(axis=2).output_shape == (2, 3, 4)
        assert source((5,)).sort().output_shape == (5,)

    def test_defaults(self) -> None:
        x = source((3, 4))
        assert wire(x.sort())["axis"] == 0
        assert wire(x.pct_rank())["axis"] == 1
        assert wire(x.slice(0, 1))["axis"] == 0
        assert wire(concat([x, x]))["axis"] == 0

    def test_names_and_labels_reach_the_wire(self) -> None:
        x = source((4, 4))
        nodes = [
            x.sqrt(name="n", label="l"),
            spd_node(3).cholesky(name="n", label="l"),
            x.solve_triangular(x, name="n", label="l"),
            x.slice(0, 1, name="n", label="l"),
            x.sort(name="n", label="l"),
            x.pct_rank(name="n", label="l"),
        ]
        for node in nodes:
            assert (wire(node)["id"], wire(node)["label"]) == ("n", "l")
        assert concat([x, x], name="joined").name == "joined"


class TestDtypes:
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_unary_ops_preserve(self, dtype: DType) -> None:
        x = source((4, 4), dtype=dtype)
        for node in (x.T, x.sqrt(), (x.T @ x).cholesky(), x.slice(0, 2), x.sort(), x.pct_rank()):
            assert node.dtype == dtype

    @pytest.mark.parametrize(
        ("left", "right", "expected"),
        [
            ("float32", "float32", "float32"),
            ("float32", "float64", "float64"),
            ("float64", "float32", "float64"),
        ],
    )
    def test_binary_ops_promote(self, left: DType, right: DType, expected: DType) -> None:
        a, b = source((3, 3), "a", left), source((3, 3), "b", right)
        for node in (a / b, a.solve_triangular(b), concat([a, b])):
            assert node.dtype == expected

    def test_concat_promotes_from_any_position(self) -> None:
        narrow = [source((2,), f"n{i}", "float32") for i in range(3)]
        assert concat(narrow).dtype == "float32"
        assert concat([*narrow, source((2,), "wide")]).dtype == "float64"


V, M, R, T3, S0 = (
    source((4,)),
    source((3, 4)),
    source((4, 4), "r"),
    source((2, 2, 2)),
    source(()),
)


class TestRejections:
    @pytest.mark.parametrize(
        "call",
        [
            lambda: V.T,
            lambda: T3.T,
            lambda: S0.T,
            lambda: V.cholesky(),
            lambda: T3.cholesky(),
            lambda: V.solve_triangular(V),
            lambda: R.solve_triangular(S0),
            lambda: R.solve_triangular(source((4, 2, 2))),
            lambda: M.slice(0, 1, axis=2),
            lambda: M.slice(0, 1, axis=-1),
            lambda: S0.slice(0, 1),
            lambda: concat([M, M], axis=2),
            lambda: concat([M, M], axis=-1),
            lambda: concat([M, V]),
            lambda: concat([S0, S0]),
            lambda: M.sort(axis=2),
            lambda: M.sort(axis=-1),
            lambda: S0.sort(),
            lambda: V.pct_rank(),
            lambda: M.pct_rank(axis=-1),
            lambda: S0.pct_rank(axis=0),
        ],
    )
    def test_wrong_rank_or_axis(self, call: Callable[[], Node]) -> None:
        with pytest.raises(DimensionalityError, match=r"node"):
            call()

    @pytest.mark.parametrize(
        "call",
        [
            lambda: M / M.T,
            lambda: M / source((3, 1)),
            lambda: M.cholesky(),
            lambda: M.solve_triangular(source((3,))),
            lambda: R.solve_triangular(source((3,))),
            lambda: R.solve_triangular(source((3, 4))),
            lambda: M.slice(2, 2),
            lambda: M.slice(2, 1),
            lambda: M.slice(-1, 2),
            lambda: M.slice(0, 4),
            lambda: concat([M, R], axis=1),
            lambda: concat([M, M.T], axis=0),
            lambda: source((3, 1)).pct_rank(),
            lambda: source((1,)).pct_rank(axis=0),
        ],
    )
    def test_extents_that_do_not_fit(self, call: Callable[[], Node]) -> None:
        with pytest.raises(ShapeMismatchError, match=r"node"):
            call()

    @pytest.mark.parametrize("shape", [(), (3,), (3, 4), (2, 2, 2)])
    def test_eye_must_be_a_square_matrix(self, shape: Shape) -> None:
        with pytest.raises(UninitializedNodeError, match="eye"):
            InitNode(shape, seed=0, distribution="eye")

    def test_eye_still_needs_a_seed(self) -> None:
        with pytest.raises(UninitializedNodeError, match="seed"):
            InitNode((3, 3), distribution="eye")

    @pytest.mark.parametrize("operands", [[], [M]])
    def test_concat_needs_two_inputs(self, operands: list[Node]) -> None:
        with pytest.raises(ValueError, match="at least 2") as excinfo:
            concat(operands)
        assert not isinstance(excinfo.value, DagBuildError)

    def test_dividing_by_a_zeros_input(self) -> None:
        zeros = InitNode((3, 4), seed=0, distribution="zeros")
        with pytest.raises(ZeroDivisionError, match="zeros"):
            M / zeros
        assert isinstance(zeros / M, DivideNode)
        assert isinstance(M / (zeros + M), DivideNode)

    def test_shape_is_reported_before_the_zero_divisor(self) -> None:
        with pytest.raises(ShapeMismatchError):
            M / InitNode((2, 2), seed=0, distribution="zeros")

    @pytest.mark.parametrize("distribution", ["uniform", "normal", "zeros", "ones"])
    def test_cholesky_of_a_raw_input(self, distribution: Any) -> None:
        with pytest.raises(ValueError, match=r"X\.T @ X.*eye") as excinfo:
            InitNode((2, 2), seed=1, distribution=distribution).cholesky()
        assert not isinstance(excinfo.value, DagBuildError)

    def test_cholesky_accepts_what_could_be_positive_definite(self) -> None:
        assert InitNode((5, 5), seed=0, distribution="eye").cholesky().output_shape == (5, 5)
        assert InitNode((1, 1), seed=1).cholesky().output_shape == (1, 1)

    @pytest.mark.parametrize(
        "call",
        [
            lambda: M.slice(0.0, 1),  # type: ignore[arg-type]
            lambda: M.slice(0, True),
            lambda: M.slice(0, 1, axis="0"),  # type: ignore[arg-type]
            lambda: M.sort(axis=1.0),  # type: ignore[arg-type]
            lambda: M.pct_rank(axis=True),
            lambda: concat([M, M], axis=None),  # type: ignore[arg-type]
            lambda: concat([M, 3.0]),  # type: ignore[list-item]
            lambda: R.solve_triangular(V, transpose=1),  # type: ignore[arg-type]
        ],
    )
    def test_bad_argument_types(self, call: Callable[[], Node]) -> None:
        with pytest.raises(TypeError):
            call()

    def test_a_scalar_over_a_node_is_still_a_type_error(self) -> None:
        with pytest.raises(TypeError):
            1.0 / M  # type: ignore[operator]


class TestRewire:
    """``rewire`` re-runs inference, so every build-time check must hold there too."""

    def test_shapes_follow_the_new_operand(self) -> None:
        node = source((2, 5)).T
        node.rewire(0, source((7, 3)))
        assert node.output_shape == (3, 7)

    @pytest.mark.parametrize(
        ("build", "index", "operand", "error"),
        [
            (lambda: M.T, 0, V, DimensionalityError),
            (lambda: M / M, 1, R, ShapeMismatchError),
            (
                lambda: M / M,
                1,
                InitNode((3, 4), seed=0, distribution="zeros"),
                ZeroDivisionError,
            ),
            (lambda: spd_node(4).cholesky(), 0, R, ValueError),
            (lambda: spd_node(4).cholesky(), 0, M, ShapeMismatchError),
            (lambda: R.solve_triangular(V), 1, source((5,)), ShapeMismatchError),
            (lambda: M.slice(1, 3), 0, source((2, 4)), ShapeMismatchError),
            (lambda: concat([M, M]), 1, R.slice(0, 2, axis=1), ShapeMismatchError),
            (lambda: M.sort(axis=1), 0, V, DimensionalityError),
            (lambda: M.pct_rank(), 0, source((3, 1)), ShapeMismatchError),
        ],
    )
    def test_checks_rerun(
        self,
        build: Callable[[], Node],
        index: int,
        operand: Node,
        error: type[Exception],
    ) -> None:
        node = build()
        before = (node.inputs, node.output_shape)
        with pytest.raises(error):
            node.rewire(index, operand)
        assert (node.inputs, node.output_shape) == before


class TestNewFieldsAreForbiddenElsewhere:
    """Negative control for the schema's conditional blocks."""

    OWNERS: dict[str, tuple[Any, set[str]]] = {
        "axis": (0, {"slice", "concat", "sort", "pct_rank"}),
        "start": (0, {"slice"}),
        "stop": (1, {"slice"}),
        "transpose": (False, {"solve_triangular"}),
        "factor": (2.0, {"scale"}),
        "modulus": (2.0, {"mod"}),
        "seed": (1, {"init"}),
        "distribution": ("ones", {"init"}),
    }
    OLD: dict[str, Callable[[], Node]] = {
        "init": lambda: M,
        "add": lambda: M + M,
        "multiply": lambda: M * M,
        "scale": lambda: M * 2.0,
        "mod": lambda: M % 3,
        "dot_product": lambda: M @ R,
        "cross_product": lambda: source((3,)).cross(source((3,), "y")),
    }

    def test_every_op_in_the_enum_is_covered(self, schema: dict[str, Any]) -> None:
        enum = schema["$defs"]["node"]["properties"]["op"]["enum"]
        assert set(enum) == set(SAMPLES) | set(self.OLD)

    @pytest.mark.parametrize("field", OWNERS)
    @pytest.mark.parametrize("op", [*OLD, *SAMPLES])
    def test_field_is_required_or_forbidden(
        self, op: str, field: str, assert_conforms: Conforms
    ) -> None:
        value, owners = self.OWNERS[field]
        output = {**self.OLD, **SAMPLES}[op]()
        document = Graph([output], dag_id="field").serialize()
        assert_conforms(document)
        broken = copy.deepcopy(document)
        target = next(n for n in broken["nodes"] if n["id"] == broken["outputs"][0])
        assert target["op"] == op
        if op in owners:
            del target[field]
        else:
            target[field] = value
        with pytest.raises(AssertionError):
            assert_conforms(broken)

    @pytest.mark.parametrize("op", SAMPLES)
    def test_operand_count_is_enforced(self, op: str, assert_conforms: Conforms) -> None:
        document = Graph([SAMPLES[op]()], dag_id="arity").serialize()
        target = next(n for n in document["nodes"] if n["id"] == document["outputs"][0])
        target["inputs"] = target["inputs"][:-1]
        with pytest.raises(AssertionError):
            assert_conforms(document)

    @pytest.mark.parametrize(
        ("field", "value"),
        [("axis", -1), ("axis", 8), ("axis", 0.5), ("start", -1), ("stop", 0)],
    )
    def test_field_ranges(self, field: str, value: float, assert_conforms: Conforms) -> None:
        document = Graph([SAMPLES["slice"]()], dag_id="range").serialize()
        document["nodes"][-1][field] = value
        with pytest.raises(AssertionError):
            assert_conforms(document)

    def test_a_rank_one_eye_is_rejected(self, assert_conforms: Conforms) -> None:
        document = Graph([InitNode((3, 3), seed=0, distribution="eye")], dag_id="e").serialize()
        assert_conforms(document)
        document["nodes"][0]["shape"] = [3]
        with pytest.raises(AssertionError):
            assert_conforms(document)


class TestNumerics:
    X = np.random.default_rng(5).standard_normal((6, 5))
    Y = np.random.default_rng(6).standard_normal((6, 5))

    def test_elementwise_and_layout(self) -> None:
        x, y = source((6, 5), "x"), source((6, 5), "y")
        values = {"x": self.X, "y": self.Y}
        assert np.array_equal(run(x.T, values), self.X.T)
        assert np.array_equal(run(x / y, values), self.X / self.Y)
        assert np.array_equal(run((x * x).sqrt(), values), np.sqrt(self.X * self.X))
        assert np.array_equal(run(x.slice(2, 5), values), self.X[2:5])
        assert np.array_equal(run(x.slice(1, 3, axis=1), values), self.X[:, 1:3])
        assert np.array_equal(run(concat([x, y, x]), values), np.vstack([self.X, self.Y, self.X]))
        assert np.array_equal(run(concat([x, y], axis=1), values), np.hstack([self.X, self.Y]))

    @pytest.mark.parametrize("axis", [0, 1])
    def test_sort(self, axis: int) -> None:
        got = run(source((6, 5)).sort(axis=axis), {"x": self.X})
        assert np.array_equal(got, np.sort(self.X, axis=axis))

    @pytest.mark.parametrize("axis", [0, 1])
    def test_pct_rank_counts_smaller_elements(self, axis: int) -> None:
        got = run(source((6, 5)).pct_rank(axis=axis), {"x": self.X})
        lines = np.moveaxis(self.X, axis, -1)
        smaller = (lines[..., None, :] < lines[..., :, None]).sum(axis=-1)
        expected = np.moveaxis(smaller, -1, axis) / (self.X.shape[axis] - 1)
        assert np.allclose(got, expected, rtol=0, atol=1e-15)

    def test_pct_rank_breaks_ties_by_index(self) -> None:
        got = run(source((5,)).pct_rank(axis=0), {"x": np.array([2.0, 1.0, 2.0, 1.0, 2.0])})
        assert np.array_equal(got, [0.5, 0.0, 0.75, 0.25, 1.0])

    def test_cholesky(self) -> None:
        a = spd(6)
        node = CholeskyNode(source((6, 6)) * 1.0)
        got = run(node, {"x": a})
        assert np.allclose(got @ got.T, a, rtol=1e-12)
        assert np.array_equal(got, np.tril(got))

    def test_cholesky_reads_only_the_lower_triangle(self) -> None:
        a = spd(4)
        garbage = np.tril(a) + np.triu(np.full((4, 4), 99.0), 1)
        node = CholeskyNode(source((4, 4)) * 1.0)
        assert np.array_equal(run(node, {"x": garbage}), run(node, {"x": a}))

    @pytest.mark.parametrize("transpose", [False, True])
    @pytest.mark.parametrize("b_shape", [(6,), (6, 3)])
    def test_solve_triangular(self, transpose: bool, b_shape: Shape) -> None:
        lower = np.linalg.cholesky(spd(6))
        b = np.random.default_rng(9).standard_normal(b_shape)
        matrix, rhs = source((6, 6), "m"), source(b_shape, "b")
        node = matrix.solve_triangular(rhs, transpose=transpose)
        got = run(node, {"m": lower + np.triu(np.ones((6, 6)), 1), "b": b})
        assert np.allclose(got, np.linalg.solve(lower.T if transpose else lower, b), rtol=1e-12)

    def test_eye(self) -> None:
        eye = InitNode((3, 3), seed=0, distribution="eye", dtype="float32")
        got = run(eye * 2.0, {})
        assert np.array_equal(got, 2.0 * np.eye(3))
        assert got.dtype == np.float32

    def test_matpow_zero_is_the_identity(self) -> None:
        assert np.array_equal(run(matpow(source((3, 3)), 0), {}), np.eye(3))

    def test_both_interpreters_agree_on_every_new_op(self) -> None:
        from test_adversarial_composites import evaluate as other

        for build in SAMPLES.values():
            document = Graph([build()], dag_id="agree").serialize(include_timestamp=False)
            key = document["outputs"][0]
            assert np.array_equal(evaluate(document, {})[key], other(document, {})[key])


class TestNodeProperties:
    def test_payload_properties(self) -> None:
        sliced = SliceNode(M, 1, 3, 0)
        assert (sliced.start, sliced.stop, sliced.axis) == (1, 3, 0)
        assert ConcatNode([M, M], 1).axis == 1
        assert SortNode(M, 1).axis == 1
        assert PctRankNode(M).axis == 1
        assert SolveTriangularNode(R, V, True).transpose is True

    def test_methods_build_the_exported_classes(self) -> None:
        assert isinstance(M.T, TransposeNode)
        assert isinstance(M.sqrt(), SqrtNode)

    def test_each_transpose_access_is_a_new_node(self) -> None:
        assert M.T is not M.T
