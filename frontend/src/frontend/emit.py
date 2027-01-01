"""How a workload script hands its graph to ``hpcctl submit``."""

import json
import sys
from pathlib import Path

from frontend.graph import Graph


def emit(graph: Graph) -> None:
    """Write the graph where the caller of this script wants it.

    ``hpcctl submit script.py`` runs the script with a file path as its first argument, and the
    graph is written there. Without an argument it is printed.

    Args:
        graph: Graph to write.

    Raises:
        CyclicDependencyError: If the graph has a cycle.
        ValueError: If two nodes have the same ID.
    """
    if len(sys.argv) > 1:
        graph.to_json(Path(sys.argv[1]))
    else:
        print(json.dumps(graph.serialize(), indent=2, allow_nan=False))
