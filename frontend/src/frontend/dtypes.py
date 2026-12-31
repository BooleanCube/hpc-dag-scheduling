"""Type aliases shared by the whole package, matching the strings the schema uses."""

from typing import Any, Literal, get_args

DType = Literal["float32", "float64"]
"""Element type of a tensor."""

Distribution = Literal["uniform", "normal", "zeros", "ones", "eye"]
"""How the engine fills an ``init`` tensor."""

OpName = Literal[
    "init",
    "add",
    "multiply",
    "divide",
    "scale",
    "mod",
    "sqrt",
    "dot_product",
    "cross_product",
    "transpose",
    "cholesky",
    "solve_triangular",
    "slice",
    "concat",
    "sort",
    "pct_rank",
]
"""The primitive operations. Each one is a kernel in the C++ engine."""

Shape = tuple[int, ...]
"""Tensor extents: ``()`` is a scalar, ``(n,)`` a vector, ``(rows, columns)`` a matrix."""

JsonDict = dict[str, Any]
"""A JSON object."""

DTYPES: tuple[str, ...] = get_args(DType)
DISTRIBUTIONS: tuple[str, ...] = get_args(Distribution)


def promote(*dtypes: DType) -> DType:
    """Return the dtype of an operation over several operands, as NumPy would.

    Args:
        *dtypes: Operand dtypes.

    Returns:
        ``"float64"`` if any operand is ``float64``, otherwise ``"float32"``.
    """
    return "float64" if "float64" in dtypes else "float32"
