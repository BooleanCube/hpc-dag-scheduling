"""wide-uniform-001 — 32 independent, perfectly uniform chains (the round-robin control).

Size class: medium graph (191 nodes), medium tensors ((128,128) matrices, 128 KiB each).

What it measures: this is the deliberate CONTROL case in which naive schedulers are supposed
to look good. Thirty-two independent 5-node chains of identical cost become ready at once;
round-robin achieves a perfect balance by construction and locality-greedy keeps each chain
on one rank. A cost-aware scheduler must *match* them here — if it loses on the uniform case,
its wins on the skewed cases are buying imbalance insurance with real overhead. Compare
against wide-skewed-001, whose independent chains differ widely in cost. (That graph also has two
matmuls per chain and no final reduction.)

Suggested: -n 2, 4 (speedup should be near-linear to 4).
"""

from frontend import Graph, emit, init, sum_tree

chains = []
for i in range(32):
    left = init((128, 128), seed=1000 + 2 * i, distribution="normal")
    right = init((128, 128), seed=1001 + 2 * i, distribution="uniform")
    chains.append(((left @ right) * 1.01) + left)

emit(
    Graph(
        [sum_tree(chains)],
        dag_id="wide-uniform-001",
        description="32 identical independent chains; the control where round-robin is optimal",
    )
)
