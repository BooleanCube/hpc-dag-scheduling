"""Tests for collecting, ordering and writing a graph."""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from frontend import (
    SCHEMA_VERSION,
    CyclicDependencyError,
    DagBuildError,
    DimensionalityError,
    Graph,
    Node,
    ShapeMismatchError,
    UninitializedNodeError,
    emit,
    init,
    label,
)
from frontend.primitives import add

Conforms = Callable[[dict[str, Any]], None]


def example() -> Graph:
    a = init((64, 32), seed=42, distribution="normal", name="lhs")
    b = init((32, 16), seed=43)
    c = (a @ b) * 0.5
    return Graph([c + c], dag_id="bench-matmul-001", description="worked example")


def test_the_whole_document(assert_conforms: Conforms) -> None:
    document = example().serialize(include_timestamp=False)
    assert_conforms(document)
    assert document["metadata"].pop("generator").startswith("frontend-builder ")
    matrix = {"output_shape": [64, 16], "dtype": "float64"}
    assert document == {
        "metadata": {
            "schema_version": SCHEMA_VERSION,
            "dag_id": "bench-matmul-001",
            "ordering": "topological",
            "description": "worked example",
        },
        "nodes": [
            {
                "id": "lhs",
                "op": "init",
                "output_shape": [64, 32],
                "dtype": "float64",
                "seed": 42,
                "shape": [64, 32],
                "distribution": "normal",
                "label": "lhs",
                "hints": {"est_flops": 2048.0},
            },
            {
                "id": "init_1",
                "op": "init",
                "output_shape": [32, 16],
                "dtype": "float64",
                "seed": 43,
                "shape": [32, 16],
                "distribution": "uniform",
                "hints": {"est_flops": 512.0},
            },
            {
                "id": "dot_product_2",
                "op": "dot_product",
                **matrix,
                "inputs": ["lhs", "init_1"],
                "hints": {"est_flops": 65536.0},
            },
            {
                "id": "scale_3",
                "op": "scale",
                **matrix,
                "inputs": ["dot_product_2"],
                "factor": 0.5,
                "hints": {"est_flops": 1024.0},
            },
            {
                "id": "add_4",
                "op": "add",
                **matrix,
                "inputs": ["scale_3", "scale_3"],
                "hints": {"est_flops": 1024.0},
            },
        ],
        "outputs": ["add_4"],
    }


def test_scalars_have_an_empty_shape(assert_conforms: Conforms) -> None:
    scalar = init(3, seed=1) @ init(3, seed=2)
    document = Graph([scalar * 2 + scalar], dag_id="scalar").serialize()
    assert_conforms(document)
    assert [node["output_shape"] for node in document["nodes"][2:]] == [[], [], []]


def test_the_same_script_gives_the_same_bytes() -> None:
    first, second = (json.dumps(example().serialize(include_timestamp=False)) for _ in range(2))
    assert first == second


def test_timestamp_and_description_are_optional(assert_conforms: Conforms) -> None:
    document = Graph([init(2, seed=1)], dag_id="d").serialize()
    assert_conforms(document)
    assert "created_at" in document["metadata"]
    assert "description" not in document["metadata"]


def test_unused_nodes_are_left_out() -> None:
    a, b = init(2, seed=1), init(2, seed=2)
    used = a * 2
    _unused = a + b
    assert Graph([used], dag_id="d").nodes() == [a, used]


def test_a_node_can_be_an_output_and_an_input_and_be_in_two_graphs() -> None:
    a = init(2, seed=1)
    b = a * 2
    assert Graph([b, a], dag_id="d").serialize()["outputs"] == ["scale_1", "init_0"]
    assert Graph([a], dag_id="e").nodes() == [a]


def test_inputs_come_first() -> None:
    a = init(4, seed=1)
    node = a
    for step in range(200):
        node = node * 2 + (a if step % 3 else node)
    order = Graph([node], dag_id="d").nodes()
    position = {item: index for index, item in enumerate(order)}
    assert all(position[i] < position[item] for item in order for i in item.inputs)
    assert len(position) == len(order) == 401


def test_deep_graphs_do_not_exhaust_the_stack() -> None:
    node = init(2, seed=1)
    for _ in range(sys.getrecursionlimit() * 5):
        node = node * 1.5
    assert len(Graph([node], dag_id="d").serialize()["nodes"]) == sys.getrecursionlimit() * 5 + 1


@pytest.mark.parametrize("dag_id", ["", "-x", "has space", "x" * 129, "a/b", "end\n"])
def test_bad_dag_ids(dag_id: str) -> None:
    with pytest.raises(ValueError, match="dag_id"):
        Graph([init(2, seed=1)], dag_id=dag_id)


def test_bad_outputs() -> None:
    a = init(2, seed=1)
    with pytest.raises(ValueError, match="at least one"):
        Graph([], dag_id="d")
    with pytest.raises(ValueError, match="repeat"):
        Graph([a, a], dag_id="d")
    with pytest.raises(TypeError, match="nodes"):
        Graph([a, 3], dag_id="d")  # type: ignore[list-item]


def test_names_must_be_unique() -> None:
    a, b = init(2, seed=1, name="same"), init(2, seed=2, name="same")
    with pytest.raises(ValueError, match="same"):
        Graph([a + b], dag_id="d").serialize()
    taken = init(2, seed=1, name="scale_1")
    with pytest.raises(ValueError, match="scale_1"):
        Graph([taken * 2], dag_id="d").serialize()


class TestCycles:
    """No operator can create a cycle, so these tests tamper with ``inputs`` to make one."""

    @staticmethod
    def ring(length: int) -> list[Node]:
        nodes = [init(2, seed=1) * 1.0]
        for _ in range(length - 1):
            nodes.append(nodes[-1] * 1.0)
        nodes[0].inputs = (nodes[-1],)
        return nodes

    @pytest.mark.parametrize("length", [1, 2, 3, 5000])
    def test_cycles_are_found(self, length: int) -> None:
        with pytest.raises(CyclicDependencyError, match="cycle") as caught:
            Graph([self.ring(length)[-1] * 2], dag_id="d").serialize()
        path = str(caught.value).split("cycle: ")[1].split(" -> ")
        assert path[0] == path[-1]
        assert len(path) == length + 1

    def test_nodes_outside_the_cycle_are_not_blamed(self) -> None:
        inside = self.ring(2)[0]
        first = init(2, seed=9, name="innocent") * 3
        with pytest.raises(CyclicDependencyError) as caught:
            Graph([add(first, inside).named("consumer")], dag_id="d").nodes()
        assert "innocent" not in str(caught.value)
        assert "consumer" not in str(caught.value)

    def test_unreachable_cycles_do_not_matter(self) -> None:
        self.ring(3)
        assert len(Graph([init(2, seed=1)], dag_id="d").nodes()) == 1


def test_emit_writes_a_file_or_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "dag.json"
    monkeypatch.setattr(sys, "argv", ["script.py", str(path)])
    emit(example())
    assert capsys.readouterr().out == ""
    written = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.setattr(sys, "argv", ["script.py"])
    emit(example())
    assert json.loads(capsys.readouterr().out)["nodes"] == written["nodes"]
    assert path.read_text(encoding="utf-8").endswith("}\n")


def test_every_build_error_has_one_base_class() -> None:
    for error in (
        ShapeMismatchError,
        DimensionalityError,
        UninitializedNodeError,
        CyclicDependencyError,
    ):
        assert issubclass(error, DagBuildError)
        assert not issubclass(error, ValueError | TypeError)


def test_changing_a_document_does_not_change_the_graph() -> None:
    graph = example()
    before = json.dumps(graph.serialize(include_timestamp=False))
    graph.serialize()["nodes"][0]["shape"].append(7)
    assert json.dumps(graph.serialize(include_timestamp=False)) == before


def test_to_json_is_stable_and_takes_any_path(tmp_path: Path) -> None:
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    graph = Graph([init(2, seed=1)], dag_id="d", description="Café σ")
    graph.to_json(first, include_timestamp=False)
    graph.to_json(str(second), include_timestamp=False)
    assert first.read_bytes() == second.read_bytes()
    document = json.loads(first.read_text(encoding="utf-8"))
    assert document["metadata"]["description"] == "Café σ"
    assert "created_at" not in document["metadata"]


def test_nan_is_never_written(tmp_path: Path) -> None:
    node = init(2, seed=1) * 2
    node.fields["factor"] = float("nan")  # no operator allows this
    with pytest.raises(ValueError, match="JSON compliant"):
        Graph([node], dag_id="d").to_json(tmp_path / "dag.json")


def test_description_must_be_text() -> None:
    with pytest.raises(TypeError, match="description"):
        Graph([init(2, seed=1)], dag_id="d", description=3)  # type: ignore[arg-type]


def test_a_label_wins_over_a_name() -> None:
    with label("block"):
        node = init(2, seed=1, name="n")
    assert Graph([node], dag_id="d").serialize()["nodes"][0]["label"] == "block"


def test_a_cycle_behind_a_second_output_is_found() -> None:
    with pytest.raises(CyclicDependencyError):
        Graph([init(2, seed=1), TestCycles.ring(2)[0]], dag_id="d").nodes()
