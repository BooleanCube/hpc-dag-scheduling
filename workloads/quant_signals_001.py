"""quant-signals-001 — eight formulaic signals over four fields.

Size class: large graph (~3,400 nodes), (1024,384) panels in blocks of 0.75 MiB.

What it represents: a signal library. Formulaic signals combine a time-series step, such as a
rolling correlation down each asset's history, with a cross-sectional step, such as ranking all
assets on one date. Here each signal ranks the rolling correlation of two ranked fields and
subtracts the ranked change of a third. The output is the average signal.

What it stresses: irregular structure with high fan-out and repeated all-to-all exchanges. A
ranking needs whole rows and a rolling window needs whole columns, so every signal changes layout
twice, and each exchange makes every new block depend on every old one. Ranked fields and their
conversions are built once and feed several signals. The three window lengths expand to different
subgraphs, so branches differ in both width and depth.

Suggested: -n 1, 2, 4, 8.
"""

from collections.abc import Sequence
from typing import NamedTuple

from frontend import Graph, InitNode, Node, concat, delta, emit, rolling_corr, sum_tree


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


SIGNALS = (
    Signal(p=0, q=1, window=5, r=2, lag=1),
    Signal(p=0, q=2, window=10, r=3, lag=2),
    Signal(p=0, q=3, window=20, r=1, lag=3),
    Signal(p=1, q=2, window=5, r=0, lag=4),
    Signal(p=1, q=3, window=10, r=2, lag=5),
    Signal(p=2, q=3, window=20, r=0, lag=1),
    Signal(p=0, q=1, window=20, r=3, lag=5),
    Signal(p=1, q=2, window=10, r=3, lag=3),
)


def build(
    *,
    rows: int = 1024,
    assets: int = 384,
    fields: int = 4,
    date_parts: int = 4,
    asset_parts: int = 4,
    signals: Sequence[Signal] = SIGNALS,
) -> Graph:
    """Build the signal library and its average.

    Args:
        rows: Dates in each field.
        assets: Columns in each field.
        fields: Number of input panels.
        date_parts: Whole-row blocks per panel.
        asset_parts: Whole-column blocks per panel.
        signals: Signals to build.

    Returns:
        A graph whose outputs are the average signal, one node per date block, covering the dates
        on which every signal is defined.
    """
    columns = split(assets, asset_parts)
    raw = [
        [
            InitNode(
                (hi - lo, assets),
                seed=22000 + 100 * f + d,
                distribution="normal",
                name=f"field_{f}_{d}",
            )
            for d, (lo, hi) in enumerate(split(rows, date_parts))
        ]
        for f in range(fields)
    ]
    raw_by_asset = [to_asset_blocks(blocks, columns) for blocks in raw]
    ranked_by_asset = [
        to_asset_blocks([block.pct_rank(axis=1) for block in blocks], columns) for blocks in raw
    ]

    # Trim to the dates every signal covers; ranges count back from the last date.
    kept = rows - max(max(s.window - 1, s.lag) for s in signals)
    dates = [(kept - lo, kept - hi) for lo, hi in split(kept, date_parts)]

    by_date: list[list[Node]] = [[] for _ in dates]
    for s in signals:
        correlated = [
            rolling_corr(p, q, s.window)
            for p, q in zip(ranked_by_asset[s.p], ranked_by_asset[s.q], strict=True)
        ]
        changed = [delta(block, s.lag) for block in raw_by_asset[s.r]]
        pairs = zip(to_date_blocks(correlated, dates), to_date_blocks(changed, dates), strict=True)
        for terms, (corr_block, delta_block) in zip(by_date, pairs, strict=True):
            terms.append(corr_block.pct_rank(axis=1) - delta_block.pct_rank(axis=1))

    return Graph(
        [sum_tree(terms, prefix="average") / len(signals) for terms in by_date],
        dag_id="quant-signals-001",
        description="8 rank/rolling-correlation signals over 4 fields, alternating between date "
        "and asset layouts",
    )


if __name__ == "__main__":
    emit(build())
