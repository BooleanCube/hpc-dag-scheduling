"""tiny-allops-002 — every schema 1.3.0 primitive and the eye input, on small tensors.

Size class: tiny graph (~20 nodes), small tensors ((6,4) panels and (4,4) matrices).

What it measures: correctness and per-op dispatch cost, not scheduling. This is the companion to
tiny-allops-001 for the ops added in 1.3.0: transpose, divide, sqrt, cholesky, solve_triangular
(both directions), slice, concat, sort, and pct_rank, plus the eye distribution. The matrix that
is factored is a Gram matrix plus the identity, so it is positive-definite for any seed, and the
divisor is a square root of at least 1. Run it first after any change to those kernels.

Suggested: -n 1, 2.
"""

from frontend import Graph, InitNode, concat, emit

x = InitNode((6, 4), seed=311, distribution="normal", name="x")
b = InitNode((4, 2), seed=312, distribution="normal", name="b")
eye = InitNode((4, 4), seed=0, distribution="eye", name="eye")
ones = InitNode((6, 4), seed=0, distribution="ones", name="ones")

lower = (x.T @ x + eye).cholesky()
solution = lower.solve_triangular(lower.solve_triangular(b), transpose=True)
normalized = x / (x * x + ones).sqrt()
rejoined = concat([normalized.slice(3, 6), normalized.slice(0, 3)])

emit(
    Graph(
        [solution, rejoined.sort(axis=0), rejoined.pct_rank(axis=1)],
        dag_id="tiny-allops-002",
        description="smoke test: the nine schema 1.3.0 primitives and the eye input",
    )
)
