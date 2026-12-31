"""quant-pca-001 — statistical factors by block subspace iteration.

Size class: medium graph (~320 nodes), (2048,1024) panel blocks, 16 MiB each.

What it represents: extracting statistical risk factors. The leading principal components of a
return panel are its common drivers. The panel here is a 4-factor signal plus noise, so its four
largest eigenvalues stand far above the rest. Subspace iteration finds them using only products
with the panel, so the panel never has to be gathered.

What it stresses: wide phases separated by narrow synchronization points. Each iteration
multiplies every block by a small basis, reduces the results to one matrix, multiplies every block
again, reduces to a (32,32) system, factors it, and broadcasts the factor back. Nothing in the
next phase can start before the reduction before it ends. Every task that touches a panel block
needs all 16 MiB of it and produces far less, and the same blocks are used in every iteration.

Suggested: -n 1, 2, 4, 8.
"""

from collections.abc import Sequence

from frontend import Graph, InitNode, Node, emit, gram, sum_tree


def build(
    *,
    blocks: int = 8,
    rows: int = 2048,
    assets: int = 1024,
    factors: int = 4,
    basis: int = 32,
    iterations: int = 4,
) -> Graph:
    """Build the panel and the subspace iteration.

    Args:
        blocks: Time blocks in the panel.
        rows: Dates per block.
        assets: Columns in the panel.
        factors: Common factors in the simulated signal.
        basis: Columns in the iterated basis; at least ``factors``.
        iterations: Orthonormalized iterations to run.

    Returns:
        A graph whose output is the ``(basis, basis)`` matrix ``Z'Z``. Its largest eigenvalues
        approximate those of ``X'X``.
    """
    loadings = InitNode((factors, assets), seed=26900, distribution="normal", name="loadings")
    ridge = InitNode((basis, basis), seed=0, distribution="eye", name="eye") * 1e-6
    x: list[Node] = []
    x_t: list[Node] = []
    q: list[Node] = []
    for b in range(blocks):
        scores = InitNode(
            (rows, factors), seed=26000 + b, distribution="normal", name=f"scores_{b}"
        )
        noise = InitNode((rows, assets), seed=26100 + b, distribution="normal", name=f"noise_{b}")
        block = scores @ loadings + noise
        x.append(block)
        x_t.append(block.T)
        q.append(InitNode((rows, basis), seed=26200 + b, distribution="normal", name=f"q_{b}"))

    def project(current: Sequence[Node], step: int) -> Node:
        """Reduce ``X'Q`` over all blocks.

        Args:
            current: Basis blocks.
            step: Iteration number, for labels.

        Returns:
            The ``(assets, basis)`` projection ``Z``.
        """
        products = [
            block_t @ basis_block for block_t, basis_block in zip(x_t, current, strict=True)
        ]
        return sum_tree(products, prefix=f"iter{step}/z")

    for step in range(iterations):
        z = project(q, step)
        y = [block @ z for block in x]
        y_t = [block.T for block in y]
        system = sum_tree(
            [left @ right for left, right in zip(y_t, y, strict=True)], prefix=f"iter{step}/yty"
        )
        lower = (system + ridge).cholesky()
        q = [lower.solve_triangular(block_t).T for block_t in y_t]

    return Graph(
        [gram(project(q, iterations))],
        dag_id="quant-pca-001",
        description="4 rounds of block subspace iteration on a 4-factor panel in 8 blocks",
    )


if __name__ == "__main__":
    emit(build())
