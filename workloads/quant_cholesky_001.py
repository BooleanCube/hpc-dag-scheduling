"""quant-cholesky-001 — a tiled mean-variance solve.

Size class: large graph (~600 nodes), (256,256) tiles of 512 KiB from (4096,256) panels of 8 MiB.

What it represents: portfolio construction. Mean-variance weights solve V w = mu, where V is the
asset covariance and mu the expected returns. V is estimated in 8 x 8 tiles, factored as V = U'U,
and solved by substitution, so no single task ever holds the whole matrix.

What it stresses: a graph that starts wide and ends narrow. Building V is 36 independent products.
The factorization is right-looking: step k factors one diagonal tile, solves for the rest of its
row, and updates every tile below, so the available parallelism shrinks with each step. The two
substitutions that follow are nearly serial. The longest path runs through every diagonal tile,
down the factorization and forward solve and back up the backward solve. Each tile is updated in
place, step by step, because the terms subtracted from it become available one step at a time.

Suggested: -n 1, 2, 4, 8.
"""

from frontend import (
    CholeskyNode,
    DotProductNode,
    Graph,
    InitNode,
    Node,
    SolveTriangularNode,
    concat,
    emit,
)


def build(*, tiles: int = 8, tile_size: int = 256, rows: int = 4096) -> Graph:
    """Build the tiled covariance, its factorization, and the solve.

    Nodes of the factorization proper are labelled ``factor/...``.

    Args:
        tiles: Tiles per side of the covariance matrix.
        tile_size: Assets per tile.
        rows: Dates in the return panel.

    Returns:
        A graph whose output is the ``(tiles * tile_size, 1)`` column of portfolio weights.
    """
    panels = [
        InitNode((rows, tile_size), seed=24000 + i, distribution="normal", name=f"x_{i}")
        for i in range(tiles)
    ]
    ridge = InitNode((tile_size, tile_size), seed=0, distribution="eye", name="eye") * 0.1

    # Upper tiles only: V is symmetric.
    a: dict[tuple[int, int], Node] = {}
    for i in range(tiles):
        left = panels[i].T
        for j in range(i, tiles):
            tile = (left @ panels[j]) / rows
            a[i, j] = tile + ridge if i == j else tile

    # V = U'U, with U[k][k] = L_k'.
    lower: list[Node] = []
    u: dict[tuple[int, int], Node] = {}
    u_t: dict[tuple[int, int], Node] = {}
    for k in range(tiles):
        lower.append(CholeskyNode(a[k, k], label=f"factor/chol_{k}"))
        for i in range(k + 1, tiles):
            u[k, i] = SolveTriangularNode(lower[k], a[k, i], label=f"factor/solve_{k}_{i}")
            u_t[k, i] = u[k, i].T
        for i in range(k + 1, tiles):
            for j in range(i, tiles):
                a[i, j] = a[i, j] - DotProductNode(
                    u_t[k, i], u[k, j], label=f"factor/update_{k}_{i}_{j}"
                )

    # Forward substitution, U'z = mu.
    z: list[Node] = [
        InitNode((tile_size, 1), seed=24100 + i, distribution="normal", name=f"mu_{i}")
        for i in range(tiles)
    ]
    for k in range(tiles):
        z[k] = lower[k].solve_triangular(z[k])
        for i in range(k + 1, tiles):
            z[i] = z[i] - u_t[k, i] @ z[k]

    # Backward substitution, U w = z.
    w = z
    for k in reversed(range(tiles)):
        w[k] = lower[k].solve_triangular(w[k], transpose=True)
        for i in range(k):
            w[i] = w[i] - u[i, k] @ w[k]

    return Graph(
        [concat(w)],
        dag_id="quant-cholesky-001",
        description="tiled covariance, 8x8 Cholesky factorization and mean-variance solve",
    )


if __name__ == "__main__":
    emit(build())
