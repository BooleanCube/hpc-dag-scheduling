"""Run a serialized DAG with NumPy, standing in for the C++ engine.

It works on the JSON document rather than on nodes, so a test that uses it also checks that the
document carries everything the engine needs.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from frontend import Graph, Node

Array = npt.NDArray[Any]
Document = dict[str, Any]


def generate(node: Document) -> Array:
    """Generate an ``init`` node's values. Random ones differ from what the engine will draw."""
    shape, rng = tuple(node["shape"]), np.random.default_rng(node["seed"])
    match node["distribution"]:
        case "zeros":
            return np.zeros(shape)
        case "ones":
            return np.ones(shape)
        case "eye":
            return np.eye(shape[0])
        case "uniform":
            return np.asarray(rng.uniform(size=shape))
        case _:
            return np.asarray(rng.standard_normal(size=shape))


def average_ranks(line: Array) -> Array:
    """Rank the values of a vector from 0. Equal values share the average of their ranks."""
    ordered = np.sort(line)
    first = np.searchsorted(ordered, line, side="left")
    last = np.searchsorted(ordered, line, side="right") - 1
    return np.asarray((first + last) / 2)


def compute(node: Document, inputs: list[Array]) -> Any:
    """Compute one node from the values of its inputs."""
    a, axis = inputs[0], node.get("axis", 0)
    match node["op"]:
        case "add":
            return a + inputs[1]
        case "multiply":
            return a * inputs[1]
        case "divide":
            return a / inputs[1]
        case "scale":
            return a * node["factor"]
        case "mod":
            return np.mod(a, node["modulus"])
        case "sqrt":
            return np.sqrt(a)
        case "dot_product":
            return np.asarray(a @ inputs[1])
        case "cross_product":
            return np.cross(a, inputs[1])
        case "transpose":
            return a.T
        case "cholesky":
            return np.linalg.cholesky(a)
        case "solve_triangular":
            lower = np.tril(a)
            return np.linalg.solve(lower.T if node["transpose"] else lower, inputs[1])
        case "slice":
            return a[(slice(None),) * axis + (slice(node["start"], node["stop"]),)]
        case "concat":
            return np.concatenate(inputs, axis=axis)
        case "sort":
            return np.sort(a, axis=axis)
        case "pct_rank":
            return np.apply_along_axis(average_ranks, axis, a) / (a.shape[axis] - 1)
        case unknown:
            raise AssertionError(f"unknown operation {unknown!r}")


def evaluate(document: Document, values: dict[str, Array] | None = None) -> dict[str, Array]:
    """Run a document in one pass, as the engine may.

    Args:
        document: Serialized graph.
        values: Values to use for ``init`` nodes, by node ID, in place of generated ones.

    Returns:
        The value of every node, by ID. Each has the shape and dtype the document promised.
    """
    env: dict[str, Array] = {}
    for node in document["nodes"]:
        if node["op"] == "init":
            value = (values or {}).get(node["id"])
            value = generate(node) if value is None else np.asarray(value)
        else:
            value = compute(node, [env[operand] for operand in node["inputs"]])
        value = np.asarray(value, dtype=node["dtype"])
        assert value.shape == tuple(node["output_shape"]), node
        env[node["id"]] = value
    return env


def run(output: Node, **values: Any) -> Array:
    """Compute one node.

    Args:
        output: Node to compute.
        **values: Values of named ``init`` nodes.

    Returns:
        The node's value.
    """
    document = Graph([output], dag_id="run").serialize()
    return evaluate(document, values)[document["outputs"][0]]


def added(outputs: Node | list[Node], *inputs: Node) -> int:
    """Count the nodes behind some outputs, without the given inputs and what is behind them."""
    outputs = [outputs] if isinstance(outputs, Node) else outputs
    everything = set(Graph(list(dict.fromkeys(outputs)), dag_id="count").nodes())
    if inputs:
        everything -= set(Graph(list(inputs), dag_id="count").nodes())
    return len(everything)
