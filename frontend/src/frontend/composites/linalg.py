"""Linear algebra: solving, regression, factorizations and eigenvectors.

Two rules prevent most failures at run time:

* ``x.T @ x`` may not be positive-definite, and never is when ``x`` has more columns than rows. Add
  a multiple of ``eye`` before solving with it.
* Vectors that take part in matrix algebra are easiest as columns of shape ``(n, 1)``.
"""

from frontend.composites.constants import eye
from frontend.composites.elementwise import log
from frontend.composites.reductions import expand, total
from frontend.exceptions import DimensionalityError, ShapeMismatchError
from frontend.node import Node, composite, is_integer, repeated_squaring
from frontend.primitives import cholesky, dot_product, init, solve_triangular, sqrt


def _require_square(name: str, a: Node) -> None:
    """Check that a node is a square matrix.

    Args:
        name: Function name, for the message.
        a: Node to check.

    Raises:
        DimensionalityError: If it is not a matrix.
        ShapeMismatchError: If it is not square.
    """
    if len(a.shape) != 2:
        raise DimensionalityError(f"{name}: needs a matrix, got {a!r}")
    if a.shape[0] != a.shape[1]:
        raise ShapeMismatchError(f"{name}: needs a square matrix, got {a!r}")


@composite
def gram(x: Node) -> Node:
    """Compute ``x.T @ x``. 2 nodes.

    Args:
        x: Matrix of shape ``(m, n)``.

    Returns:
        A symmetric ``(n, n)`` matrix.

    Raises:
        DimensionalityError: If ``x`` is not a matrix.
    """
    return x.T @ x


@composite
def matpow(a: Node, exponent: int) -> Node:
    """Multiply a matrix by itself repeatedly, by repeated squaring. 6 nodes for a power of 64.

    Args:
        a: Square matrix.
        exponent: Integer of at least 0. A power of 0 is ``eye`` and does not depend on ``a``.

    Returns:
        ``a @ a @ ... @ a``.

    Raises:
        DimensionalityError: If ``a`` is not a matrix.
        ShapeMismatchError: If ``a`` is not square.
        ValueError: If ``exponent`` is not an integer of at least 0.
    """
    _require_square("matpow", a)
    if is_integer(exponent) and exponent == 0:
        return eye(a.shape[0], dtype=a.dtype)
    return repeated_squaring(a, exponent, dot_product)


@composite
def solve_spd(a: Node, b: Node) -> Node:
    """Solve ``a @ x = b`` for a symmetric positive-definite ``a``. 3 nodes.

    Args:
        a: Square matrix, such as a covariance.
        b: Vector or matrix with as many rows as ``a``.

    Returns:
        ``x``, shaped like ``b``.

    Raises:
        DimensionalityError: If ``a`` is not a matrix, or ``b`` not a vector or matrix.
        ShapeMismatchError: If ``a`` is not square, or the row counts differ.
        ValueError: If ``a`` is a random input, which is not positive-definite.
    """
    lower = cholesky(a)
    return solve_triangular(lower, solve_triangular(lower, b), transpose=True)


@composite
def inverse_spd(a: Node) -> Node:
    """Invert a symmetric positive-definite matrix. 4 nodes.

    To compute ``inverse @ b``, :func:`solve_spd` is faster and more accurate.

    Args:
        a: Square matrix.

    Returns:
        The inverse.

    Raises:
        DimensionalityError: If ``a`` is not a matrix.
        ShapeMismatchError: If ``a`` is not square.
        ValueError: If ``a`` is a random input, which is not positive-definite.
    """
    _require_square("inverse_spd", a)
    return solve_spd(a, eye(a.shape[0], dtype=a.dtype))


@composite
def diagonal(a: Node) -> Node:
    """Extract the diagonal of a square matrix. 4 nodes.

    Args:
        a: Square matrix of shape ``(n, n)``.

    Returns:
        A column of shape ``(n, 1)``.

    Raises:
        DimensionalityError: If ``a`` is not a matrix.
        ShapeMismatchError: If ``a`` is not square.
    """
    _require_square("diagonal", a)
    return total(a * eye(a.shape[0], dtype=a.dtype), axis=1)


@composite
def diagonal_matrix(column: Node) -> Node:
    """Place a column on the diagonal of a matrix of zeros. 4 nodes.

    Args:
        column: Column of shape ``(n, 1)``.

    Returns:
        A matrix of shape ``(n, n)``.

    Raises:
        DimensionalityError: If ``column`` is not a column.
    """
    size = column.shape[0] if column.shape else 1
    return expand(column, size, axis=1) * eye(size, dtype=column.dtype)


@composite
def trace(a: Node) -> Node:
    """Add up the diagonal of a square matrix. 6 nodes.

    Args:
        a: Square matrix.

    Returns:
        A scalar of shape ``()``.

    Raises:
        DimensionalityError: If ``a`` is not a matrix.
        ShapeMismatchError: If ``a`` is not square.
    """
    _require_square("trace", a)
    return total(a * eye(a.shape[0], dtype=a.dtype))


@composite
def norm(x: Node) -> Node:
    """Take the Euclidean norm of a vector, or the Frobenius norm of a matrix. 4 or 6 nodes.

    Args:
        x: Vector or matrix.

    Returns:
        A scalar of shape ``()``.

    Raises:
        DimensionalityError: If ``x`` is not a vector or matrix.
    """
    return sqrt(total(x * x))


@composite
def log_det_spd(a: Node) -> Node:
    """Take the logarithm of a symmetric positive-definite matrix's determinant. 43 nodes.

    Args:
        a: Square matrix.

    Returns:
        A scalar of shape ``()``.

    Raises:
        DimensionalityError: If ``a`` is not a matrix.
        ShapeMismatchError: If ``a`` is not square.
        ValueError: If ``a`` is a random input, which is not positive-definite.
    """
    return total(log(diagonal(cholesky(a)))) * 2


@composite
def regress(x: Node, y: Node, *, penalty: float = 0.0, weights: Node | None = None) -> Node:
    """Fit a linear regression by least squares. 9 nodes, or 12 with weights.

    With a penalty this is ridge regression. Without one, ``x`` needs more rows than columns and no
    redundant columns. Add a column of ones to ``x`` for an intercept.

    Args:
        x: Features, of shape ``(observations, features)``.
        y: Targets, of shape ``(observations,)`` or ``(observations, targets)``.
        penalty: Multiple of ``eye`` added to ``x.T @ x``.
        weights: Optional column of shape ``(observations, 1)`` with a weight for each observation.

    Returns:
        Coefficients, of shape ``(features,)`` or ``(features, targets)``.

    Raises:
        DimensionalityError: If ``x`` is not a matrix, or ``weights`` not a column.
        ShapeMismatchError: If the numbers of observations differ.
        ValueError: If ``penalty`` is negative.
    """
    if penalty < 0:
        raise ValueError(f"regress: penalty must not be negative, got {penalty!r}")
    if len(x.shape) != 2:
        raise DimensionalityError(f"regress: x must be a matrix, got {x!r}")
    features = x.shape[1]
    left = (x if weights is None else x * expand(weights, features, axis=1)).T
    system = left @ x + eye(features, dtype=x.dtype) * penalty
    return solve_spd(system, left @ y)


@composite
def qr(x: Node) -> tuple[Node, Node]:
    """Factor a matrix into orthonormal columns and an upper triangle. 6 nodes.

    Uses the Cholesky factor of ``x.T @ x``, so it needs columns that are clearly independent.

    Args:
        x: Matrix of shape ``(m, n)`` with ``m >= n``.

    Returns:
        ``(q, r)`` with ``x = q @ r``.

    Raises:
        DimensionalityError: If ``x`` is not a matrix.
        ShapeMismatchError: If ``x`` has more columns than rows.
    """
    if len(x.shape) == 2 and x.shape[0] < x.shape[1]:
        raise ShapeMismatchError(f"qr: needs at least as many rows as columns, got {x!r}")
    transposed = x.T
    lower = cholesky(transposed @ x)
    return solve_triangular(lower, transposed).T, lower.T


@composite
def leading_eigenvectors(a: Node, count: int, *, seed: int, iterations: int = 20) -> Node:
    """Approximate the eigenvectors of the largest eigenvalues, by orthogonal iteration.

    Each iteration multiplies by ``a`` and makes the columns orthonormal again, one after another.
    The error shrinks each time by the ratio of the first eigenvalue left out to the last one kept.
    ``6 * iterations + 6`` nodes.

    Args:
        a: Symmetric positive-semidefinite matrix of shape ``(n, n)``, such as a covariance.
        count: Number of eigenvectors.
        seed: Seed of the random starting point.
        iterations: Number of iterations.

    Returns:
        A matrix of shape ``(n, count)`` with orthonormal columns. The eigenvalues are
        ``diagonal(v.T @ a @ v)``.

    Raises:
        DimensionalityError: If ``a`` is not a matrix.
        ShapeMismatchError: If ``a`` is not square, or has fewer than ``count`` rows.
        ValueError: If ``iterations`` is less than 1.
    """
    _require_square("leading_eigenvectors", a)
    if iterations < 1:
        raise ValueError(f"leading_eigenvectors: iterations must be positive, got {iterations}")
    start = init((a.shape[0], count), seed=seed, distribution="normal", dtype=a.dtype)
    basis = _orthonormal(start)
    for _ in range(iterations):
        basis = _orthonormal(a @ basis)
    return basis


def _orthonormal(x: Node) -> Node:
    """Make the columns of a matrix orthonormal. 5 nodes.

    Args:
        x: Matrix with at least as many rows as columns.

    Returns:
        The first factor of :func:`qr`.
    """
    return qr(x)[0]
