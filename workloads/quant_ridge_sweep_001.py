"""quant-ridge-sweep-001 — walk-forward ridge regression over a penalty grid.

Size class: large graph (1,155 nodes), (2048,512) feature blocks, 8 MiB each.

What it represents: choosing a regularization strength without using future data. Each fold trains
on eight consecutive time blocks and is scored on the block that follows, by the correlation
between prediction and outcome. The score of each penalty is its mean over the folds.

What it stresses: a few large shared hubs feeding many solves. The expensive products are computed
once per block and reused by every fold whose window covers that block. Each fold's summed system is
then a pair of nodes consumed by all six penalties, so the graph narrows to four pairs of hubs
before widening to 24 independent factorizations of (512,512) systems. Scoring adds a long tail of
tiny nodes to every branch.

Suggested: -n 1, 2, 4, 8.
"""

from collections.abc import Sequence

from frontend import (
    Graph,
    Node,
    concat,
    corr,
    emit,
    eye,
    init,
    label,
    solve_spd,
    sum_tree,
)


def build(
    *,
    blocks: int = 12,
    rows: int = 2048,
    features: int = 512,
    train_blocks: int = 8,
    penalties: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0),
) -> Graph:
    """Build the penalty sweep.

    Args:
        blocks: Time blocks of data, oldest first.
        rows: Observations per block.
        features: Columns in each feature block.
        train_blocks: Consecutive blocks each fold trains on; the next one is its test block.
        penalties: Ridge penalties to score.

    Returns:
        A graph whose output is the ``(len(penalties), 1)`` column of mean scores.
    """
    beta = init((features, 1), seed=23900, distribution="normal", name="beta") * 0.1
    x: list[Node] = []
    y: list[Node] = []
    xtx: list[Node] = []
    xty: list[Node] = []
    for b in range(blocks):
        block = init((rows, features), seed=23000 + b, distribution="normal", name=f"x_{b}")
        noise = init((rows, 1), seed=23100 + b, distribution="normal", name=f"noise_{b}")
        target = block @ beta + noise
        block_t = block.T
        x.append(block)
        y.append(target)
        xtx.append(block_t @ block)
        xty.append(block_t @ target)

    identity = eye(features).named("eye")
    ridges = [identity * penalty for penalty in penalties]

    scores: list[list[Node]] = [[] for _ in penalties]
    for test in range(train_blocks, blocks):
        window = slice(test - train_blocks, test)
        with label(f"fold_{test}"):
            system = sum_tree(xtx[window])
            moment = sum_tree(xty[window])
            for column, ridge in zip(scores, ridges, strict=True):
                fitted = solve_spd(system + ridge, moment)
                column.append(corr(x[test] @ fitted, y[test]))

    means = [sum_tree(column) / len(column) for column in scores]
    return Graph(
        [concat(means)],
        dag_id="quant-ridge-sweep-001",
        description="walk-forward ridge: 4 folds by 6 penalties over 12 shared Gram blocks",
    )


if __name__ == "__main__":
    emit(build())
