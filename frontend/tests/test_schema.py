"""Tests that the schema accepts what this package writes, and refuses anything else."""

import copy
import json
import math
import random
from collections.abc import Callable
from typing import Any, get_args

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from numpy_engine import evaluate

from frontend import (
    SCHEMA_VERSION,
    DagBuildError,
    Graph,
    Node,
    cholesky,
    concat,
    cross_product,
    eye,
    gram,
    init,
    pct_rank,
    solve_triangular,
    sort,
    sqrt,
)
from frontend.dtypes import DISTRIBUTIONS, OpName
from frontend.node import MAX_LABEL_LENGTH, NODE_ID_PATTERN
from frontend.primitives import MAX_EXTENT, MAX_RANK, MAX_SEED

Conforms = Callable[[dict[str, Any]], None]

x = init((4, 4), seed=1)
y = init((4, 4), seed=2)
vector = init(3, seed=3)

ONE_OF_EACH: dict[str, Node] = {
    "init": x,
    "add": x + y,
    "multiply": x * y,
    "divide": x / y,
    "scale": x * 2.0,
    "mod": x % 3,
    "sqrt": sqrt(x),
    "dot_product": x @ y,
    "cross_product": cross_product(vector, vector),
    "transpose": x.T,
    "cholesky": cholesky(gram(x) + eye(4)),
    "solve_triangular": solve_triangular(x, y),
    "slice": x[1:3],
    "concat": concat([x, y]),
    "sort": sort(x),
    "pct_rank": pct_rank(x),
}

FIELDS: dict[str, tuple[Any, set[str]]] = {
    "seed": (1, {"init"}),
    "shape": ([4, 4], {"init"}),
    "distribution": ("ones", {"init"}),
    "factor": (2.0, {"scale"}),
    "modulus": (2.0, {"mod"}),
    "transpose": (False, {"solve_triangular"}),
    "start": (0, {"slice"}),
    "stop": (1, {"slice"}),
    "axis": (0, {"slice", "concat", "sort", "pct_rank"}),
}
"""An example value of every special field, and the operations that need it."""


def document_of(op: str) -> dict[str, Any]:
    return copy.deepcopy(Graph([ONE_OF_EACH[op]], dag_id="d").serialize())


def test_schema_and_package_agree(schema: dict[str, Any]) -> None:
    Draft202012Validator.check_schema(schema)
    definitions = schema["$defs"]
    node = definitions["node"]["properties"]
    assert set(node["op"]["enum"]) == set(get_args(OpName)) == set(ONE_OF_EACH)
    assert set(node["distribution"]["enum"]) == set(DISTRIBUTIONS)
    assert definitions["metadata"]["properties"]["schema_version"]["examples"] == [SCHEMA_VERSION]
    assert definitions["shape"]["maxItems"] == MAX_RANK
    assert definitions["shape"]["items"]["maximum"] == MAX_EXTENT
    assert node["seed"]["maximum"] == MAX_SEED
    assert node["label"]["maxLength"] == MAX_LABEL_LENGTH
    assert definitions["nodeId"]["pattern"] == rf"^{NODE_ID_PATTERN.pattern}$(?!\n)"


@pytest.mark.parametrize("op", ONE_OF_EACH)
def test_every_operation_conforms(op: str, assert_conforms: Conforms) -> None:
    document = document_of(op)
    assert document["nodes"][-1]["op"] == op
    assert_conforms(document)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("op", ONE_OF_EACH)
def test_a_field_is_either_required_or_forbidden(
    op: str, field: str, assert_conforms: Conforms
) -> None:
    value, owners = FIELDS[field]
    document = document_of(op)
    if op in owners:
        del document["nodes"][-1][field]
    else:
        document["nodes"][-1][field] = value
    with pytest.raises(AssertionError):
        assert_conforms(document)


@pytest.mark.parametrize("op", ONE_OF_EACH)
def test_the_number_of_inputs_is_checked(op: str, assert_conforms: Conforms) -> None:
    inputs = document_of(op)["nodes"][-1].get("inputs", [])
    wrong = [inputs[:-1]]
    if op != "concat":  # the only operation with any number of inputs
        wrong.append([*inputs, "init_0"])
    for bad in wrong:
        document = document_of(op)
        document["nodes"][-1]["inputs"] = bad
        with pytest.raises(AssertionError):
            assert_conforms(document)


@pytest.mark.parametrize("op", [op for op in ONE_OF_EACH if op != "init"])
def test_inputs_are_required(op: str, assert_conforms: Conforms) -> None:
    document = document_of(op)
    del document["nodes"][-1]["inputs"]
    with pytest.raises(AssertionError):
        assert_conforms(document)


@pytest.mark.parametrize(
    ("op", "field", "value"),
    [
        ("slice", "axis", -1),
        ("slice", "axis", 8),
        ("slice", "axis", 0.5),
        ("sort", "axis", 2),
        ("pct_rank", "output_shape", [4]),
        ("sort", "output_shape", []),
        ("transpose", "output_shape", [4, 4, 4]),
        ("cholesky", "output_shape", [4]),
        ("dot_product", "output_shape", [4, 4, 4]),
        ("solve_triangular", "output_shape", []),
        ("cross_product", "output_shape", [4]),
        ("slice", "start", -1),
        ("slice", "stop", 0),
        ("mod", "modulus", 0),
        ("mod", "modulus", -1),
        ("mod", "modulus", float("inf")),
        ("scale", "factor", "2"),
        ("scale", "factor", float("-inf")),
        ("init", "seed", -1),
        ("init", "seed", 2**64),
        ("init", "shape", [0]),
        ("init", "shape", [2**63]),
        ("init", "distribution", "cauchy"),
        ("add", "op", "subtract"),
        ("add", "dtype", "int64"),
        ("add", "id", "1st"),
        ("add", "id", "end\n"),
        ("add", "output_shape", [1] * 9),
        ("add", "label", None),
        ("add", "device", "gpu0"),
        ("add", "hints", {"est_flops": -1}),
    ],
)
def test_bad_values_are_refused(op: str, field: str, value: Any, assert_conforms: Conforms) -> None:
    document = document_of(op)
    document["nodes"][-1][field] = value
    with pytest.raises(AssertionError):
        assert_conforms(document)


def test_eye_must_be_a_matrix(assert_conforms: Conforms) -> None:
    document = Graph([eye(3)], dag_id="d").serialize()
    assert_conforms(document)
    for field in ("shape", "output_shape"):
        for bad in ([3], [3, 3, 3]):
            document = Graph([eye(3)], dag_id="d").serialize()
            document["nodes"][0][field] = bad
            with pytest.raises(AssertionError):
                assert_conforms(document)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("created_at", "yesterday"),
        ("cluster_ip", "10.0.0.1"),
        ("ordering", "random"),
        ("schema_version", "1.3"),
        ("schema_version", "1.3.0\n"),
        ("dag_id", ""),
        ("dag_id", "end\n"),
    ],
)
def test_bad_metadata_is_refused(field: str, value: str, assert_conforms: Conforms) -> None:
    document = document_of("add")
    document["metadata"][field] = value
    with pytest.raises(AssertionError):
        assert_conforms(document)


@pytest.mark.parametrize("part", ["metadata", "nodes", "outputs"])
def test_every_part_is_required(part: str, assert_conforms: Conforms) -> None:
    document = document_of("add")
    del document[part]
    with pytest.raises(AssertionError):
        assert_conforms(document)


@pytest.mark.parametrize("seed", range(40))
def test_whatever_can_be_built_is_valid(seed: int, assert_conforms: Conforms) -> None:
    """Nothing checks a DAG after this package, so anything it accepts must be right.

    Combines operations at random. Those the package refuses are skipped; the rest must give a
    document that follows the schema, refers only to earlier nodes, and runs with the promised
    shapes, which ``evaluate`` asserts.
    """
    rng = random.Random(seed)
    shapes: list[tuple[int, ...]] = [(), (3,), (4,), (3, 3), (3, 4), (4, 3), (4, 4), (2, 3, 4)]
    nodes = [init(shape, seed=index, dtype="float64") for index, shape in enumerate(shapes)]
    steps: list[Callable[[Node, Node], Node]] = [
        lambda a, b: a + b,
        lambda a, b: a * b,
        lambda a, b: a / b,
        lambda a, b: a @ b,
        lambda a, _: a * rng.choice([-1.5, 0, 1e300, math.inf, math.nan]),
        lambda a, _: a % rng.choice([2, 0, -1]),
        lambda a, _: a.T,
        lambda a, _: sqrt(a * a),
        lambda a, _: a[rng.randint(-5, 5) : rng.randint(-5, 5)],
        lambda a, b: concat([a, b], axis=rng.randint(-1, 2)),
        lambda a, _: sort(a, axis=rng.randint(-1, 2)),
        lambda a, _: pct_rank(a, axis=rng.randint(-1, 2)),
        lambda a, _: cholesky(gram(a) + eye(a.shape[-1])),
        lambda a, b: solve_triangular(a, b, transpose=rng.random() < 0.5),
        lambda a, b: cross_product(a, b),
    ]
    refused = 0
    for _ in range(150):
        try:
            nodes.append(rng.choice(steps)(rng.choice(nodes), rng.choice(nodes)))
        except (DagBuildError, ValueError, TypeError, ZeroDivisionError, IndexError):
            refused += 1
    assert 0 < refused < 150
    document = Graph(nodes, dag_id="random").serialize()
    assert_conforms(json.loads(json.dumps(document, allow_nan=False)))
    seen: set[str] = set()
    for node in document["nodes"]:
        assert seen.issuperset(node.get("inputs", []))
        assert node["id"] not in seen
        seen.add(node["id"])
    assert seen.issuperset(document["outputs"])
    runnable = [n for n in nodes if _runs_on_any_data(n)]
    with np.errstate(all="ignore"):
        evaluate(Graph(runnable, dag_id="random").serialize())


def _runs_on_any_data(node: Node) -> bool:
    """Return whether no factorization or solve, which depend on the data, is behind a node."""
    behind = Graph([node], dag_id="d").nodes()
    return not any(other.op in ("cholesky", "solve_triangular") for other in behind)
