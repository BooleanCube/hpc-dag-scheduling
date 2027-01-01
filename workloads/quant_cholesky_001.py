"""quant-cholesky-001 — a tiled mean-variance solve.

Size class: large graph (607 nodes), (256,256) tiles of 512 KiB from (4096,256) panels of 8 MiB.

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
    Graph,
    Node,
    cholesky,
    concat,
    emit,
    eye,
    init,
    label,
    solve_triangular,
)


def build(*, tiles: int = 8, tile_size: int = 256, rows: int = 4096) -> Graph:
    """Build the tiled covariance, its factorization, and the solve.

    Nodes of the factorization proper are labelled ``factor``.

    Args:
        tiles: Tiles per side of the covariance matrix.
        tile_size: Assets per tile.
        rows: Dates in the return panel.

    Returns:
        A graph whose output is the ``(tiles * tile_size, 1)`` column of portfolio weights.
    """
    panels = [
        init((rows, tile_size), seed=24000 + i, distribution="normal", name=f"x_{i}")
        for i in range(tiles)
    ]
    ridge = eye(tile_size).named("eye") * 0.1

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
        with label("factor"):
            lower.append(cholesky(a[k, k]))
        for i in range(k + 1, tiles):
            with label("factor"):
                u[k, i] = solve_triangular(lower[k], a[k, i])
            u_t[k, i] = u[k, i].T
        for i in range(k + 1, tiles):
            for j in range(i, tiles):
                with label("factor"):
                    update = u_t[k, i] @ u[k, j]
                a[i, j] = a[i, j] - update

    # Forward substitution, U'z = mu.
    z: list[Node] = [
        init((tile_size, 1), seed=24100 + i, distribution="normal", name=f"mu_{i}")
        for i in range(tiles)
    ]
    for k in range(tiles):
        z[k] = solve_triangular(lower[k], z[k])
        for i in range(k + 1, tiles):
            z[i] = z[i] - u_t[k, i] @ z[k]

    # Backward substitution, U w = z.
    w = z
    for k in reversed(range(tiles)):
        w[k] = solve_triangular(lower[k], w[k], transpose=True)
        for i in range(k):
            w[i] = w[i] - u[i, k] @ w[k]

    return Graph(
        [concat(w)],
        dag_id="quant-cholesky-001",
        description="tiled covariance, 8x8 Cholesky factorization and mean-variance solve",
    )


if __name__ == "__main__":
    emit(build())
