"""Splitting a large tensor into blocks, so that several machines can work on it at once.

One node runs on one machine. A single ``(1000000, 500)`` product therefore cannot use a cluster,
but the same data as 8 blocks of rows can. A blocked matrix is simply a list of nodes.
"""

from collections.abc import Sequence

from frontend.node import Node, composite
from frontend.primitives import concat, require_axis, require_matrix, slice_axis


def split_range(length: int, parts: int) -> list[tuple[int, int]]:
    """Cut ``0, ..., length - 1`` into consecutive ranges of nearly equal size. No nodes.

    Args:
        length: Number of indices.
        parts: Number of ranges.

    Returns:
        ``(start, stop)`` of each range. Longer ones come first.

    Raises:
        ValueError: If ``parts`` is not between 1 and ``length``.
    """
    if not 1 <= parts <= length:
        raise ValueError(f"split_range: cannot cut {length} into {parts} non-empty ranges")
    size, extra = divmod(length, parts)
    starts = [part * size + min(part, extra) for part in range(parts + 1)]
    return list(zip(starts, starts[1:], strict=False))


@composite
def split(x: Node, parts: int, axis: int = 0) -> list[Node]:
    """Cut a tensor into blocks along an axis. 1 node per block.

    If the data comes from ``init``, create one ``init`` per block instead, each with its own seed.
    That way no machine ever has to hold everything.

    Args:
        x: Tensor to cut.
        parts: Number of blocks.
        axis: Axis to cut along.

    Returns:
        The blocks, in order. ``concat`` joins them again.

    Raises:
        DimensionalityError: If the axis does not exist.
        ValueError: If there are more blocks than indices.
    """
    require_axis("split", x, axis)
    ranges = split_range(x.shape[axis], parts)
    return [slice_axis(x, start, stop, axis) for start, stop in ranges]


@composite
def reblock(blocks: Sequence[Node], ranges: Sequence[tuple[int, int]], axis: int) -> list[Node]:
    """Change a blocked matrix from blocks of rows to blocks of columns, or back.

    Rolling statistics need whole columns and rankings need whole rows, so a panel often has to
    change between the two. Every new block needs a piece of every old one: an all-to-all exchange.
    ``(len(blocks) + 1) * len(ranges)`` nodes.

    Args:
        blocks: Two or more blocks, in order, cut along the other axis.
        ranges: Range of indices along ``axis`` in each new block, as from :func:`split_range`.
        axis: Axis to cut along: 1 for blocks of columns, 0 for blocks of rows.

    Returns:
        One new block per range.

    Raises:
        DimensionalityError: If the blocks are not matrices.
        ShapeMismatchError: If the blocks do not fit together, or a range reaches outside them.
        ValueError: If there are fewer than 2 blocks.
    """
    for block in blocks:
        require_matrix("reblock", block)
    return [
        concat([slice_axis(block, start, stop, axis) for block in blocks], axis=1 - axis)
        for start, stop in ranges
    ]
