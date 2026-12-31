"""quant-research-day-001 — from raw fields to a simulated profit, end to end.

Size class: large graph (~3,000 nodes), (1024,256) panels in blocks of 0.5 MiB.

What it represents: one full research pass. Six signals are built from four fields, combined with
weights fitted to next-day returns on the first half of the sample, and traded on the second half
through a mean-variance optimizer with transaction costs.

Timing: no step uses returns from after the date it trades on. The fit pairs each date's signals
with the next date's returns, all within the first half. The covariance uses only the first half.
A trade on date d is decided from signals known at d - 1 and earns the return of date d.

What it stresses: phases with different shapes in one graph. Signal construction is wide and
irregular, with all-to-all exchanges between date and asset layouts. The fit is many small
reductions meeting in a single (6,6) solve that everything downstream waits for. The simulation is
a sequential chain, because each day's holdings depend on the previous ones.

Suggested: -n 1, 2, 4, 8.
"""

from collections.abc import Sequence
from typing import NamedTuple

from frontend import (
    AddNode,
    Graph,
    InitNode,
    Node,
    concat,
    delta,
    emit,
    gram,
    rolling_corr,
    solve_spd,
    sum_tree,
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


def split(total: int, parts: int) -> list[tuple[int, int]]:
    """Cut ``range(total)`` into contiguous ranges of nearly equal length.

    Args:
        total: Length to cut.
        parts: Number of ranges.

    Returns:
        Half-open ``(start, stop)`` ranges, longer ones first.
    """
    size, extra = divmod(total, parts)
    edges = [i * size + min(i, extra) for i in range(parts + 1)]
    return list(zip(edges, edges[1:], strict=False))


def to_asset_blocks(date_blocks: Sequence[Node], columns: Sequence[tuple[int, int]]) -> list[Node]:
    """Convert a panel from whole-row blocks to whole-column blocks, an all-to-all exchange.

    Args:
        date_blocks: Blocks of consecutive dates, each holding every asset.
        columns: Asset range of each block to build.

    Returns:
        One block per asset range, each holding every date.
    """
    return [concat([b.slice(lo, hi, axis=1) for b in date_blocks], axis=0) for lo, hi in columns]


def to_date_blocks(asset_blocks: Sequence[Node], dates: Sequence[tuple[int, int]]) -> list[Node]:
    """Convert a panel from whole-column blocks to whole-row blocks, an all-to-all exchange.

    Args:
        asset_blocks: Blocks of consecutive assets. Their last row is the panel's last date; rows
            lost to rolling windows are missing from the start.
        dates: Date range of each block to build, counted BACK from the end of the panel, so blocks
            of different lengths line up.

    Returns:
        One block per date range, each holding every asset.
    """
    rows = asset_blocks[0].output_shape[0]
    return [
        concat([b.slice(rows - first, rows - last, axis=0) for b in asset_blocks], axis=1)
        for first, last in dates
    ]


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
    sizes = [hi - lo for lo, hi in split(rows, date_parts)]
    fields: list[list[Node]] = [
        [
            InitNode(
                (size, assets),
                seed=28000 + 100 * f + d,
                distribution="normal",
                name=f"field_{f}_{d}",
            )
            for d, size in enumerate(sizes)
        ]
        for f in range(RETURNS)
    ]
    loadings = InitNode((factors, assets), seed=28900, distribution="normal", name="loadings")
    returns: list[Node] = []
    for d, size in enumerate(sizes):
        scores = InitNode(
            (size, factors), seed=28300 + d, distribution="normal", name=f"scores_{d}"
        )
        noise = InitNode((size, assets), seed=28400 + d, distribution="normal", name=f"noise_{d}")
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
    raw_by_asset = [to_asset_blocks(blocks, columns) for blocks in fields]
    ranked_by_asset = [
        to_asset_blocks([block.pct_rank(axis=1) for block in blocks], columns) for blocks in fields
    ]
    built: list[list[Node]] = []
    for s in signals:
        correlated = [
            rolling_corr(p, q, s.window)
            for p, q in zip(ranked_by_asset[s.p], ranked_by_asset[s.q], strict=True)
        ]
        changed = [delta(block, s.lag) for block in raw_by_asset[s.r]]
        pairs = zip(to_date_blocks(correlated, dates), to_date_blocks(changed, dates), strict=True)
        built.append([c.pct_rank(axis=1) - d.pct_rank(axis=1) for c, d in pairs])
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
    assets = targets[0].output_shape[1]
    right = InitNode((assets, 1), seed=0, distribution="ones", name="sum_assets")
    left = [
        InitNode((1, t.output_shape[0]), seed=0, distribution="ones", name=f"sum_dates_{b}")
        for b, t in enumerate(targets)
    ]

    def total_product(a: Sequence[Node], b: Sequence[Node], prefix: str) -> Node:
        """Sum the elementwise product of two blocked panels to a ``(1, 1)`` node.

        Args:
            a: Blocks of the first panel.
            b: Blocks of the second panel.
            prefix: Label prefix for the reduction.

        Returns:
            The sum over all dates and assets.
        """
        parts = [ones @ ((x * y) @ right) for ones, x, y in zip(left, a, b, strict=True)]
        return sum_tree(parts, prefix=prefix)

    # The system is symmetric: build the upper triangle and reuse it.
    entries: dict[tuple[int, int], Node] = {}
    for i in range(count):
        for j in range(i, count):
            entries[i, j] = total_product(signals[i], signals[j], f"fit/a_{i}_{j}")
            entries[j, i] = entries[i, j]
    system = concat([concat([entries[i, j] for j in range(count)], axis=1) for i in range(count)])
    moment = concat([total_product(s, targets, f"fit/b_{i}") for i, s in enumerate(signals)])
    ridge = InitNode((count, count), seed=0, distribution="eye", name="fit_eye") * penalty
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
    built = make_signals(fields, signals, split(assets, asset_parts), dates)

    # Fit on pairs (t, t + 1) that both lie in the first half.
    targets: list[Node] = []
    for d in range(train):
        offset = starts[d] - d * block + 1
        same_block = returns[d].slice(offset, block)
        if d + 1 < train:
            targets.append(concat([same_block, returns[d + 1].slice(0, 1)]))
        else:
            targets.append(same_block)
    training = [
        [s[d] if d + 1 < train else s[d].slice(0, targets[d].output_shape[0]) for d in range(train)]
        for s in built
    ]
    weights = fit_weights(training, targets, penalty)

    eye = InitNode((assets, assets), seed=0, distribution="eye", name="eye")
    sample = sum_tree([gram(r) for r in returns[:train]], prefix="risk/gram") / half
    risk = (sample + eye * 1e-4).cholesky()

    ones_t = InitNode((1, assets), seed=0, distribution="ones", name="sum_trades")
    smoothing = InitNode((assets, 1), seed=0, distribution="ones", name="smoothing") * 1e-12
    holdings: Node = InitNode((assets, 1), seed=0, distribution="zeros", name="flat")
    profits: list[Node] = []
    for date in range(half, rows, rebalance):
        known = date - 1  # The last date whose signals exist before this trade.
        d = known // block
        row = known - starts[d]
        snapshot = concat([s[d].slice(row, row + 1) for s in built])
        forecast = snapshot.T @ weights
        target = risk.solve_triangular(risk.solve_triangular(forecast), transpose=True)
        previous = holdings
        holdings = AddNode(previous * 0.9, target * 0.1, name=f"holdings_{date}")
        trade = holdings - previous
        cost = (ones_t @ (trade * trade + smoothing).sqrt()) * 0.001
        today = returns[date // block].slice(date % block, date % block + 1)
        profits.append(today @ holdings - cost)

    return Graph(
        [concat(profits)],
        dag_id="quant-research-day-001",
        description="signals, ridge fit, mean-variance targets and a 16-trade simulation in one "
        "graph",
    )


if __name__ == "__main__":
    emit(build())
