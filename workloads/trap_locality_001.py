"""trap-locality-001 — an all-to-all shuffle stage that no placement can make local.

Size class: medium graph (144 nodes), (512,512) matrices (2 MiB each) crossing every edge.

What it measures: communication scheduling when locality is impossible. Stage 1 builds eight
independent 2 MiB producer tensors. Stage 2 has eight consumers, and EVERY consumer combines scaled
copies of ALL EIGHT producers — an 8x8 bipartite shuffle. A locality-greedy scheduler that parks
each consumer next to "its" producer still owes four remote operands per consumer at -n 2 and six at
-n 4; there is no clever placement, only good *overlap* (starting transfers early, pipelining the
reduction while data arrives). Schedulers that win here win on communication scheduling, not
placement luck. Compare -n 1 (zero transfers) against -n 4 to price the shuffle itself.

Suggested: -n 1, 2, 4.
"""

from frontend import Graph, emit, init, sum_tree

producers = []
for i in range(8):
    a = init((512, 512), seed=4000 + 2 * i, distribution="normal")
    b = init((512, 512), seed=4001 + 2 * i, distribution="uniform")
    producers.append(a @ b)

consumers = [sum_tree([p * (1.0 / (i + j + 1)) for j, p in enumerate(producers)]) for i in range(8)]

emit(
    Graph(
        consumers,
        dag_id="trap-locality-001",
        description="8x8 all-to-all shuffle of 2 MiB tensors; locality cannot win, overlap can",
    )
)
