"""tiny-allops-001 — the arithmetic and product primitives, on small tensors.

Size class: tiny graph (10 nodes), small tensors ((8,8) matrices and (3,) vectors).

What it measures: correctness and per-op dispatch cost, not scheduling. This is the smoke case:
init, add, multiply, scale, mod, dot_product and cross_product all appear (the other nine primitives
are in tiny-allops-002), with multiple outputs of differing rank (matrix, vector, and the engine's
rank-0 buffer path is covered elsewhere). Run it first after any engine change; if this case is
wrong or slow, nothing else is worth measuring.

Suggested: -n 1, 2.
"""

from frontend import Graph, cross_product, emit, init

a = init((8, 8), seed=301, distribution="normal", name="a")
b = init((8, 8), seed=302, distribution="uniform", name="b")
v = init((3,), seed=303, name="v")
w = init((3,), seed=304, dtype="float32", name="w")

product = a @ b
hadamard = a * b
summed = product + hadamard
scaled = summed * 0.25
reduced = scaled % 11.0
normal = cross_product(v, w)

emit(
    Graph(
        [reduced, normal],
        dag_id="tiny-allops-001",
        description="smoke case: arithmetic and product primitives, mixed dtypes and ranks",
    )
)
