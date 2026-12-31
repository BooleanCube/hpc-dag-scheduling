"""quant-covariance-001 — one risk model at four half-lives, blended with a factor model.

Size class: medium graph (~200 nodes), (1024,1024) matrices, 8 MiB each.

What it represents: covariance estimation. A risk desk weights recent returns more heavily than
old ones, and keeps several half-lives because short ones react quickly and long ones are stable.
Each estimate is then shrunk halfway toward a factor model, B F B' plus a diagonal, which is well
conditioned even when the sample estimate is not.

What it stresses: shared products followed by overlapping reductions. The panel is split into 16
time blocks, and each block's Gram matrix is computed once. All four half-lives then reduce the
SAME 16 matrices with different weights, so every Gram matrix has four consumers and every
reduction moves full-size matrices. The products are compute-bound; the reductions are
memory-bound.

Suggested: -n 1, 2, 4, 8.
"""

from collections.abc import Sequence

from frontend import Graph, InitNode, Node, emit, gram, sum_tree


def build(
    *,
    blocks: int = 16,
    rows: int = 1024,
    assets: int = 1024,
    half_lives: Sequence[int] = (2, 4, 8, 16),
    factors: int = 16,
    factor_rows: int = 4096,
) -> Graph:
    """Build the blended covariance estimates.

    Args:
        blocks: Time blocks in the return panel, oldest first.
        rows: Dates per block.
        assets: Columns in the panel.
        half_lives: Half-lives, in blocks; one output each.
        factors: Factors in the factor model.
        factor_rows: Dates of factor returns.

    Returns:
        A graph with one ``(assets, assets)`` output per half-life.
    """
    grams = [
        gram(InitNode((rows, assets), seed=20000 + b, distribution="normal", name=f"x_{b}"))
        for b in range(blocks)
    ]

    exposures = InitNode((assets, factors), seed=20100, distribution="normal", name="exposures")
    factor_returns = InitNode(
        (factor_rows, factors), seed=20101, distribution="normal", name="factor_returns"
    )
    eye = InitNode((assets, assets), seed=0, distribution="eye", name="eye")
    factor_cov = gram(factor_returns) / factor_rows
    model = (exposures @ factor_cov) @ exposures.T + eye * 0.5
    half_model = model * 0.5

    outputs: list[Node] = []
    for half_life in half_lives:
        weights = [0.5 ** ((blocks - 1 - b) / half_life) for b in range(blocks)]
        scale = 1.0 / (rows * sum(weights))
        sample = sum_tree(
            [g * (w * scale) for g, w in zip(grams, weights, strict=True)],
            prefix=f"halflife{half_life}",
        )
        outputs.append(sample * 0.5 + half_model)
    return Graph(
        outputs,
        dag_id="quant-covariance-001",
        description="covariance at 4 half-lives from 16 shared Gram blocks, blended with a "
        "factor model",
    )


if __name__ == "__main__":
    emit(build())
