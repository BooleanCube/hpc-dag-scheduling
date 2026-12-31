"""tiny-allops-002 — the linear algebra, layout and ordering primitives, on small tensors.

Size class: tiny graph (19 nodes), small tensors ((6,4) panels and (4,4) matrices).

What it measures: correctness and per-op dispatch cost, not scheduling. This is the companion to
tiny-allops-001 for the other nine primitives: transpose, divide, sqrt, cholesky, solve_triangular
(both directions), slice, concat, sort, and pct_rank, plus the eye distribution. The matrix that
is factored is a Gram matrix plus the identity, so it is positive-definite for any seed, and the
divisor is a square root of at least 1. Run it first after any change to those kernels.

Suggested: -n 1, 2.
"""

from frontend import (
    Graph,
    cholesky,
    concat,
    emit,
    eye,
    init,
    ones,
    pct_rank,
    solve_triangular,
    sort,
    sqrt,
)

x = init((6, 4), seed=311, distribution="normal", name="x")
b = init((4, 2), seed=312, distribution="normal", name="b")
identity = eye(4).named("eye")
unit = ones((6, 4)).named("ones")

lower = cholesky(x.T @ x + identity)
solution = solve_triangular(lower, solve_triangular(lower, b), transpose=True)
normalized = x / sqrt(x * x + unit)
rejoined = concat([normalized[3:6], normalized[0:3]])

emit(
    Graph(
        [solution, sort(rejoined, axis=0), pct_rank(rejoined, axis=1)],
        dag_id="tiny-allops-002",
        description="smoke test: nine linear algebra, layout and ordering primitives, and eye",
    )
)
