"""quant-montecarlo-var-001 — simulated portfolio losses and their tail.

Size class: medium graph (313 nodes), (4096,256) scenario blocks, 8 MiB each.

What it represents: portfolio risk by simulation. Correlated asset moves are drawn from a
covariance matrix, the portfolio is revalued to second order with its delta and gamma, and the
loss distribution is summarised by two numbers: the 99% VaR, which is the loss exceeded in 1% of
scenarios, and the expected shortfall, which is the average loss in that worst 1%.

What it stresses: one broadcast, wide independent work, and one gather. A single small
factorization must finish before any block can use its random draws, and all 32 blocks need its
result. The blocks are identical in cost, and share only that factor, the gamma, the delta and a
vector of ones. Their results are 32 KiB each, gathered
into one vector for a global sort that no block can begin early.

Suggested: -n 1, 2, 4, 8.
"""

from frontend import (
    Graph,
    Node,
    cholesky,
    concat,
    emit,
    eye,
    gram,
    init,
    ones,
    quantile,
    sort,
)


def build(
    *,
    blocks: int = 32,
    paths: int = 4096,
    assets: int = 256,
    history: int = 1024,
    tail: float = 0.01,
) -> Graph:
    """Build the simulation and its tail statistics.

    Args:
        blocks: Independent scenario blocks.
        paths: Scenarios per block.
        assets: Assets in the portfolio.
        history: Dates of returns behind the covariance.
        tail: Tail probability; 0.01 gives the 99% VaR.

    Returns:
        A graph with two outputs: the VaR, of shape ``(1,)``, and the rank-0 expected shortfall.
    """
    panel = init((history, assets), seed=25000, distribution="normal", name="history")
    ridge = eye(assets).named("eye") * 0.01
    factor_t = cholesky(gram(panel) / history + ridge).T
    delta = init((assets,), seed=25001, distribution="normal", name="delta")
    gamma = init((assets, assets), seed=25002, distribution="normal", name="gamma") * 0.05
    each_asset = ones(assets).named("ones")

    pnl: list[Node] = []
    for b in range(blocks):
        draws = init((paths, assets), seed=25100 + b, distribution="normal", name=f"z_{b}")
        moves = (draws @ factor_t) * 0.01
        curvature = ((moves @ gamma) * moves) @ each_asset
        pnl.append(moves @ delta + curvature * 0.5)

    # Both statistics read the same global sort.
    ordered = sort(concat(pnl))
    worst = max(1, int(tail * blocks * paths))
    worst_ones = ones(worst).named("worst_ones")
    value_at_risk = -quantile(ordered, tail, is_sorted=True)
    shortfall = (ordered[:worst] @ worst_ones) * (-1.0 / worst)
    return Graph(
        [value_at_risk, shortfall],
        dag_id="quant-montecarlo-var-001",
        description="99% VaR and expected shortfall from 32 blocks of 4096 delta-gamma scenarios",
    )


if __name__ == "__main__":
    emit(build())
