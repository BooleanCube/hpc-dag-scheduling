"""Errors raised while building a DAG.

These cover every logical error, so that no invalid DAG reaches the engine. Bad arguments that are
not bad maths, such as an unknown dtype, raise the built-in ``ValueError`` or ``TypeError``.
"""


class DagBuildError(Exception):
    """Base class for every error detected while building a DAG."""


class ShapeMismatchError(DagBuildError):
    """Operand dimensions do not line up."""


class DimensionalityError(DagBuildError):
    """An operand has the wrong number of dimensions."""


class UninitializedNodeError(DagBuildError):
    """An ``init`` node has a missing or invalid seed or shape."""


class CyclicDependencyError(DagBuildError):
    """The graph contains a cycle."""
