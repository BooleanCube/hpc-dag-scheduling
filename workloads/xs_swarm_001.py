"""xs-swarm-001 — 1,399 nodes of near-zero work: the big-graph/small-data extreme.

Size class: extra-large graph (1,399 nodes), every tensor a (4,) vector (32 bytes).

What it measures: raw graph-processing throughput — parse, topological bookkeeping, task
dispatch, and completion tracking at a node count where per-task fixed costs dominate
utterly. Forty chains of thirty tiny ops run in parallel, cross-linked to their neighbour
chain every ten steps so the graph is genuinely connected (a scheduler cannot trivially
treat it as 40 sealed silos), then folded by a final reduction. Wall-clock here is almost
pure scheduler-and-runtime overhead per node; divide the makespan by 1,399 and track that
number across engine versions. Compare against xl-dense-chain-001 — the graphs are opposite
corners of the (nodes x bytes) plane, and a scheduler tuned for one often embarrasses
itself on the other.

Suggested: -n 1, 2, 4.
"""

from frontend import Graph, Node, emit, init, sum_tree

CHAINS = 40
DEPTH = 30


heads: list[Node] = [init((4,), seed=10300 + i, distribution="uniform") for i in range(CHAINS)]
for step in range(1, DEPTH + 1):
    heads = [h * (1.0 + 0.001 * step) for h in heads]
    if step % 10 == 0:
        heads = [h + heads[(i + 1) % CHAINS] for i, h in enumerate(heads)]

emit(
    Graph(
        [sum_tree(heads)],
        dag_id="xs-swarm-001",
        description="40 cross-linked chains of 30 tiny ops (1,399 nodes); overhead throughput",
    )
)
