"""quant-xsection-001 — 256 daily cross-sectional regressions and one gather.

Size class: large graph (~3,300 nodes), (1000,32) exposures per date, 250 KiB each.

What it represents: estimating factor returns. On every date, asset returns are regressed on the
assets' factor exposures by weighted least squares, and the coefficients are that date's factor
returns. Stacked over time, they give the factor covariance used by a risk model.

What it stresses: hundreds of independent tiny pipelines, then one gather. Each date is a
13-node chain of sub-millisecond work with no edges to any other date, so per-task overhead is
visible and there is no parallelism to find beyond the width. The final concat has 256 inputs of
256 bytes each, and everything after it is a single short tail.

Suggested: -n 1, 2, 4, 8.
"""

from frontend import Graph, InitNode, Node, concat, emit, gram, solve_spd


def build(*, dates: int = 256, assets: int = 1000, factors: int = 32) -> Graph:
    """Build the regressions and the factor covariance.

    Args:
        dates: Number of independent regressions.
        assets: Observations per regression.
        factors: Coefficients per regression.

    Returns:
        A graph whose output is the ``(factors, factors)`` second-moment matrix of the estimated
        factor returns.
    """
    spread = InitNode((1, factors), seed=0, distribution="ones", name="spread")
    ridge = InitNode((factors, factors), seed=0, distribution="eye", name="eye") * 1e-6

    rows: list[Node] = []
    for d in range(dates):
        seed = 21000 + 3 * d
        exposures = InitNode((assets, factors), seed=seed, distribution="normal", name=f"b_{d}")
        weights = InitNode((assets, 1), seed=seed + 1, distribution="uniform", name=f"w_{d}")
        returns = InitNode((assets, 1), seed=seed + 2, distribution="normal", name=f"r_{d}")
        # (W B)' serves both sides of the normal equations.
        weighted_t = (exposures * (weights @ spread)).T
        coefficients = solve_spd(weighted_t @ exposures + ridge, weighted_t @ returns)
        rows.append(coefficients.T)

    return Graph(
        [gram(concat(rows)) / dates],
        dag_id="quant-xsection-001",
        description="256 independent weighted regressions of 1000 assets on 32 factors, then "
        "one gather",
    )


if __name__ == "__main__":
    emit(build())
