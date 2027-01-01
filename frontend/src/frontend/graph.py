"""The :class:`Graph`: collects the nodes behind some outputs and writes them as JSON."""

import copy
import json
import re
from collections import Counter, deque
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Final

from frontend.dtypes import JsonDict
from frontend.exceptions import CyclicDependencyError
from frontend.node import Node

SCHEMA_VERSION: Final = "1.3.0"
"""Version of ``shared/dag_schema.json`` that this package writes."""

DAG_ID_PATTERN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
"""What the schema allows as a DAG ID."""


class Graph:
    """A complete DAG, found by walking back from its outputs.

    Nodes that no output depends on are left out.

    Attributes:
        outputs: Nodes whose results the engine writes out.
        dag_id: Name of the DAG.
        description: Free text, or ``None``.
    """

    def __init__(
        self, outputs: Sequence[Node], *, dag_id: str, description: str | None = None
    ) -> None:
        """Collect a graph.

        Args:
            outputs: Nodes whose results the engine writes out. At least one, no duplicates.
            dag_id: Name of the DAG: letters, digits, ``_``, ``.`` and ``-``; at most 128
                characters.
            description: Optional free text.

        Raises:
            TypeError: If an output is not a node, or ``description`` is not text.
            ValueError: If there are no outputs, one is repeated, or ``dag_id`` is not legal.
        """
        self.outputs = tuple(outputs)
        self.dag_id = dag_id
        self.description = description
        if not self.outputs:
            raise ValueError("a graph needs at least one output")
        for output in self.outputs:
            if not isinstance(output, Node):
                raise TypeError(f"outputs must be nodes, got {type(output).__name__}")
        if len(set(self.outputs)) < len(self.outputs):
            raise ValueError(f"outputs must not repeat, got {self.outputs}")
        if not isinstance(description, str | None):
            raise TypeError(f"description must be text, got {description!r}")
        if not DAG_ID_PATTERN.fullmatch(dag_id):
            raise ValueError(f"dag_id must match {DAG_ID_PATTERN.pattern!r}, got {dag_id!r}")

    def nodes(self) -> list[Node]:
        """Return every node the outputs depend on, each one after its inputs.

        The order is the same on every run.

        Returns:
            The nodes in topological order.

        Raises:
            CyclicDependencyError: If a node depends on itself. Operators and functions cannot
                create such a graph.
        """
        reachable: set[Node] = set()
        stack = list(self.outputs)
        while stack:
            node = stack.pop()
            if node not in reachable:
                reachable.add(node)
                stack.extend(node.inputs)

        # Kahn's algorithm: repeatedly take a node whose inputs have all been taken. A node used
        # twice by the same consumer counts twice, on both sides.
        in_order = sorted(reachable, key=lambda node: node.sequence)
        waiting_for = {node: len(node.inputs) for node in in_order}
        consumers: dict[Node, list[Node]] = {node: [] for node in in_order}
        for node in in_order:
            for operand in node.inputs:
                consumers[operand].append(node)
        ready = deque(node for node in in_order if not node.inputs)
        ordered: list[Node] = []
        while ready:
            node = ready.popleft()
            ordered.append(node)
            for consumer in consumers[node]:
                waiting_for[consumer] -= 1
                if waiting_for[consumer] == 0:
                    ready.append(consumer)

        if len(ordered) < len(reachable):
            cycle = _find_cycle(reachable.difference(ordered))
            path = " -> ".join(repr(node) for node in cycle)
            raise CyclicDependencyError(f"the graph has a cycle: {path}")
        return ordered

    def serialize(self, *, include_timestamp: bool = True) -> JsonDict:
        """Convert the graph to a document that follows ``shared/dag_schema.json``.

        Args:
            include_timestamp: Whether to record the time. Without it, the same script always gives
                the same document.

        Returns:
            The document.

        Raises:
            CyclicDependencyError: If the graph has a cycle.
            ValueError: If two nodes have the same ID.
        """
        nodes = self.nodes()
        ids = {node: node.name or f"{node.op}_{index}" for index, node in enumerate(nodes)}
        if len(set(ids.values())) < len(ids):
            repeated = sorted(key for key, uses in Counter(ids.values()).items() if uses > 1)
            raise ValueError(f"node names must be unique, got duplicates of {repeated}")

        metadata: JsonDict = {
            "schema_version": SCHEMA_VERSION,
            "dag_id": self.dag_id,
            "ordering": "topological",
        }
        if include_timestamp:
            metadata["created_at"] = datetime.now(UTC).isoformat()
        if self.description is not None:
            metadata["description"] = self.description
        metadata["generator"] = f"frontend-builder {version('frontend')}"
        return {
            "metadata": metadata,
            "nodes": [_node_document(node, ids) for node in nodes],
            "outputs": [ids[node] for node in self.outputs],
        }

    def to_json(self, path: str | Path, *, include_timestamp: bool = True) -> None:
        """Write the graph to a JSON file.

        Args:
            path: File to write.
            include_timestamp: As in :meth:`serialize`.

        Raises:
            CyclicDependencyError: If the graph has a cycle.
            ValueError: If two nodes have the same ID.
        """
        document = self.serialize(include_timestamp=include_timestamp)
        text = json.dumps(document, indent=2, allow_nan=False) + "\n"
        Path(path).write_text(text, encoding="utf-8")


def _node_document(node: Node, ids: dict[Node, str]) -> JsonDict:
    """Convert one node to its JSON object.

    Args:
        node: Node to convert.
        ids: ID of every node in the graph.

    Returns:
        The object. Optional fields that do not apply are left out, as the schema requires.
    """
    document: JsonDict = {
        "id": ids[node],
        "op": node.op,
        "output_shape": list(node.shape),
        "dtype": node.dtype,
    }
    if node.inputs:
        document["inputs"] = [ids[operand] for operand in node.inputs]
    document.update(copy.deepcopy(node.fields))
    label = node.label or node.name
    if label:
        document["label"] = label
    document["hints"] = {"est_flops": node.est_flops}
    return document


def _find_cycle(stuck: set[Node]) -> list[Node]:
    """Find a cycle to show in the error message.

    Args:
        stuck: Nodes that a topological sort could not order. Each has an input in this set.

    Returns:
        Nodes along the cycle, each depending on the next, with the first repeated at the end.
    """
    path = [min(stuck, key=lambda node: node.sequence)]
    while path[-1] not in path[:-1]:
        path.append(next(operand for operand in path[-1].inputs if operand in stuck))
    return path[path.index(path[-1]) :]
