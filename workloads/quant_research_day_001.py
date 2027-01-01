"""quant-research-day-001 — from raw fields to a simulated profit, end to end.

Size class: large graph (3,696 nodes), (1024,256) panels in blocks of 0.5 MiB.

What it represents: one full research pass. Six signals are built from four fields, combined with
weights fitted to next-day returns on the first half of the sample, and traded on the second half
through a mean-variance optimizer with transaction costs.

Timing: no step uses returns from after the date it trades on. The fit pairs each date's signals
with the next date's returns, all within the first half. The covariance uses only the first half.
A trade on date d is decided from signals known at d - 1 and earns the return of date d.

What it stresses: phases with different shapes in one graph. Signal construction is wide and
irregular, with all-to-all exchanges between date and asset layouts. The fit is many small
reductions meeting in a single (6,6) solve that everything downstream waits for. The simulation is
a sequential chain, because each trade's holdings depend on the previous ones.
Trades happen every 32 dates, and only the returns of those dates are scored.

Suggested: -n 1, 2, 4, 8.
"""

from collections.abc import Sequence
from typing import NamedTuple

from frontend import (
    Graph,
    Node,
    cholesky,
    concat,
    delta,
    emit,
    eye,
    gram,
    init,
    ones,
    pct_rank,
    reblock,
    rolling_corr,
    solve_spd,
    solve_triangular,
    split_range,
    sqrt,
    sum_tree,
    zeros,
)


class Signal(NamedTuple):
    """One signal: ``pct_rank(rolling_corr(rank(p), rank(q), window)) - pct_rank(delta(r, lag))``.

    Attributes:
        p: Index of the first correlated field.
        q: Index of the second correlated field.
        window: Rows in the correlation window.
        r: Index of the differenced field.
        lag: Rows to difference over.
    """

    p: int
    q: int
    window: int
    r: int
    lag: int


RETURNS = 3
"""Index of the field that holds returns."""

SIGNALS = (
    Signal(p=0, q=1, window=5, r=2, lag=1),
    Signal(p=0, q=2, window=10, r=3, lag=2),
    Signal(p=1, q=3, window=20, r=0, lag=3),
    Signal(p=1, q=2, window=5, r=3, lag=5),
    Signal(p=2, q=3, window=10, r=1, lag=4),
    Signal(p=0, q=3, window=20, r=2, lag=2),
)


def make_fields(rows: int, assets: int, factors: int, date_parts: int) -> list[list[Node]]:
    """Build the input panels in date blocks.

    Args:
        rows: Dates in each field.
        assets: Columns in each field.
        factors: Common factors in the return field.
        date_parts: Whole-row blocks per panel.

    Returns:
        Three independent fields, then daily returns of about 1-2% with a factor structure.
    """
    sizes = [hi - lo for lo, hi in split_range(rows, date_parts)]
    fields: list[list[Node]] = [
        [
            init(
                (size, assets),
                seed=28000 + 100 * f + d,
                distribution="normal",
                name=f"field_{f}_{d}",
            )
            for d, size in enumerate(sizes)
        ]
        for f in range(RETURNS)
    ]
    loadings = init((factors, assets), seed=28900, distribution="normal", name="loadings")
    returns: list[Node] = []
    for d, size in enumerate(sizes):
        scores = init((size, factors), seed=28300 + d, distribution="normal", name=f"scores_{d}")
        noise = init((size, assets), seed=28400 + d, distribution="normal", name=f"noise_{d}")
        returns.append((scores @ loadings + noise) * 0.01)
    return [*fields, returns]


def make_signals(
    fields: Sequence[Sequence[Node]],
    signals: Sequence[Signal],
    columns: Sequence[tuple[int, int]],
    dates: Sequence[tuple[int, int]],
) -> list[list[Node]]:
    """Build every signal in date blocks.

    Args:
        fields: Input panels in date blocks.
        signals: Signals to build.
        columns: Asset range of each whole-column block.
        dates: Date range of each output block, counted back from the last date.

    Returns:
        For each signal, one node per date range.
    """

    def to_dates(blocks: Sequence[Node]) -> list[Node]:
        """Convert asset blocks to date blocks.

        Args:
            blocks: Asset blocks. Rolling windows cost them their first rows, so dates are found by
                counting back from the last row.

        Returns:
            One block per date range.
        """
        rows = blocks[0].shape[0]
        return reblock(blocks, [(rows - first, rows - last) for first, last in dates], axis=0)

    raw_by_asset = [reblock(blocks, columns, axis=1) for blocks in fields]
    ranked_by_asset = [
        reblock([pct_rank(block) for block in blocks], columns, axis=1) for blocks in fields
    ]
    built: list[list[Node]] = []
    for s in signals:
        correlated = [
            rolling_corr(p, q, s.window)
            for p, q in zip(ranked_by_asset[s.p], ranked_by_asset[s.q], strict=True)
        ]
        changed = [delta(block, s.lag) for block in raw_by_asset[s.r]]
        pairs = zip(to_dates(correlated), to_dates(changed), strict=True)
        built.append([pct_rank(c) - pct_rank(d) for c, d in pairs])
    return built


def fit_weights(signals: Sequence[Sequence[Node]], targets: Sequence[Node], penalty: float) -> Node:
    """Fit ridge weights that combine the signals into a return forecast.

    Args:
        signals: For each signal, its training blocks.
        targets: Next-day returns aligned with those blocks.
        penalty: Ridge penalty.

    Returns:
        The ``(len(signals), 1)`` weight column.
    """
    count = len(signals)
    assets = targets[0].shape[1]
    right = ones((assets, 1)).named("sum_assets")
    left = [ones((1, t.shape[0])).named(f"sum_dates_{b}") for b, t in enumerate(targets)]

    def total_product(a: Sequence[Node], b: Sequence[Node]) -> Node:
        """Sum the elementwise product of two blocked panels to a ``(1, 1)`` node.

        Args:
            a: Blocks of the first panel.
            b: Blocks of the second panel.

        Returns:
            The sum over all dates and assets.
        """
        parts = [row @ ((x * y) @ right) for row, x, y in zip(left, a, b, strict=True)]
        return sum_tree(parts)

    # The system is symmetric: build the upper triangle and reuse it.
    entries: dict[tuple[int, int], Node] = {}
    for i in range(count):
        for j in range(i, count):
            entries[i, j] = total_product(signals[i], signals[j])
            entries[j, i] = entries[i, j]
    system = concat([concat([entries[i, j] for j in range(count)], axis=1) for i in range(count)])
    moment = concat([total_product(s, targets) for s in signals])
    ridge = eye(count).named("fit_eye") * penalty
    return solve_spd(system + ridge, moment)


def build(
    *,
    rows: int = 1024,
    assets: int = 256,
    factors: int = 4,
    date_parts: int = 4,
    asset_parts: int = 4,
    rebalance: int = 32,
    penalty: float = 1.0,
    signals: Sequence[Signal] = SIGNALS,
) -> Graph:
    """Build the whole research pipeline.

    Holdings after the trade on date ``d`` are the node named ``holdings_<d>``.

    Args:
        rows: Dates in each field; a multiple of ``date_parts``.
        assets: Columns in each field.
        factors: Common factors in the return field.
        date_parts: Whole-row blocks per panel; even, so that half of them are the training half.
        asset_parts: Whole-column blocks per panel.
        rebalance: Dates between trades.
        penalty: Ridge penalty of the signal weights.
        signals: Signals to build and combine.

    Returns:
        A graph whose output is the column of profits net of costs, one row per trade date.

    Raises:
        ValueError: If ``rows`` or ``date_parts`` does not divide as described.
    """
    if date_parts % 2 or rows % date_parts:
        raise ValueError("date_parts must be even and must divide rows")
    block = rows // date_parts
    half = rows // 2
    train = date_parts // 2

    fields = make_fields(rows, assets, factors, date_parts)
    returns = fields[RETURNS]

    # Signal blocks line up with the field blocks, minus the dates before every signal is defined.
    first = max(max(s.window - 1, s.lag) for s in signals)
    starts = [max(first, d * block) for d in range(date_parts)]
    dates = [(rows - start, rows - (d + 1) * block) for d, start in enumerate(starts)]
    built = make_signals(fields, signals, split_range(assets, asset_parts), dates)

    # Fit on pairs (t, t + 1) that both lie in the first half.
    targets: list[Node] = []
    for d in range(train):
        offset = starts[d] - d * block + 1
        same_block = returns[d][offset:block]
        if d + 1 < train:
            targets.append(concat([same_block, returns[d + 1][:1]]))
        else:
            targets.append(same_block)
    training = [
        [s[d] if d + 1 < train else s[d][: targets[d].shape[0]] for d in range(train)]
        for s in built
    ]
    weights = fit_weights(training, targets, penalty)

    identity = eye(assets).named("eye")
    sample = sum_tree([gram(r) for r in returns[:train]]) / half
    risk = cholesky(sample + identity * 1e-4)

    ones_t = ones((1, assets)).named("sum_trades")
    smoothing = ones((assets, 1)).named("smoothing") * 1e-12
    holdings: Node = zeros((assets, 1)).named("flat")
    profits: list[Node] = []
    for date in range(half, rows, rebalance):
        known = date - 1  # The last date whose signals exist before this trade.
        d = known // block
        row = known - starts[d]
        snapshot = concat([s[d][row : row + 1] for s in built])
        forecast = snapshot.T @ weights
        target = solve_triangular(risk, solve_triangular(risk, forecast), transpose=True)
        previous = holdings
        holdings = (previous * 0.9 + target * 0.1).named(f"holdings_{date}")
        trade = holdings - previous
        cost = (ones_t @ sqrt(trade * trade + smoothing)) * 0.001
        today = returns[date // block][date % block : date % block + 1]
        profits.append(today @ holdings - cost)

    return Graph(
        [concat(profits)],
        dag_id="quant-research-day-001",
        description="signals, ridge fit, mean-variance targets and a 16-trade simulation in one "
        "graph",
    )


if __name__ == "__main__":
    emit(build())
