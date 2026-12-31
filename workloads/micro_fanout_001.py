"""micro-fanout-001 — one tiny source fanning out to 16 independent branches.

Size class: small graph (~48 nodes), tiny tensors ((64,) vectors, 512 B each).

What it measures: fan-out placement and small-message handling. All 16 branches become ready
the moment the single init completes, so the scheduler faces a pure placement decision with
negligible compute per task. Because every branch costs the same, this is a *fair* case for
round-robin — it is the reduction tree afterwards (log-depth, shrinking width) that separates
schedulers: the pairwise adds force cross-rank communication whose cost dwarfs the arithmetic.
A scheduler that scatters the branches maximally pays for it in the reduction.

Suggested: -n 1, 2, 4.
"""

from frontend import Graph, emit, init, sum_tree

x = init((64,), seed=202, distribution="uniform", name="src")
branches = [(x * float(k + 1)) % 7.3 for k in range(16)]

emit(
    Graph(
        [sum_tree(branches)],
        dag_id="micro-fanout-001",
        description="16-way fan-out from one tiny source into a log-depth reduction",
    )
)
