"""Functions applied to every element separately. All keep the shape of their input.

The accuracies stated here are for ``float64``. ``float32`` carries about 7 digits, and ``exp``,
``log`` and what is built on them lose one or two of those: expect errors near 1e-5.
"""

import math
from typing import Final, Literal

from frontend.composites.constants import constant, ones
from frontend.composites.reductions import sum_tree
from frontend.node import Node, composite, is_integer, is_number, repeated_squaring
from frontend.primitives import require_nodes, sqrt

Series = Literal["sin", "cos", "sinh", "cosh", "exp"]
"""Functions :func:`maclaurin` can expand."""

_SERIES: Final[dict[str, tuple[int, int, int]]] = {
    "sin": (1, 2, -1),
    "cos": (0, 2, -1),
    "sinh": (1, 2, 1),
    "cosh": (0, 2, 1),
    "exp": (0, 1, 1),
}
"""First power, step between powers, and ratio of signs, of each series."""

_MANTISSA_BITS: Final = {"float64": 53, "float32": 24}
_NEGLIGIBLE: Final = {"float64": 1e-150, "float32": 1e-18}
"""Far below any real data, yet large enough that its square does not vanish entirely."""


# ------------------------------------------------------------------------------------------------
# Comparisons and conditions
# ------------------------------------------------------------------------------------------------


@composite
def absolute(x: Node) -> Node:
    """Take the absolute value. 2 nodes.

    Args:
        x: Operand, below about 1e150 in size (1e19 for ``float32``) so its square is finite.

    Returns:
        ``|x|``.
    """
    return sqrt(x * x)


@composite
def sign(x: Node) -> Node:
    """Return -1, 0 or 1 according to the sign. 6 nodes.

    Args:
        x: Operand. Values below 1e-140 in size (1e-12 for ``float32``) may give a fraction.

    Returns:
        The sign of every element.
    """
    return x / (absolute(x) + _NEGLIGIBLE[x.dtype])


@composite
def maximum(a: Node, b: Node | float) -> Node:
    """Take the larger of two values. 7 nodes, or 10 when ``b`` is a number.

    Args:
        a: First operand.
        b: Second operand: a node of the same shape, or a number.

    Returns:
        ``max(a, b)``, accurate to the rounding error of the operand that is larger in size.
    """
    return (a + b + absolute(a - b)) / 2


@composite
def minimum(a: Node, b: Node | float) -> Node:
    """Take the smaller of two values. 8 nodes, or 11 when ``b`` is a number.

    Args:
        a: First operand.
        b: Second operand: a node of the same shape, or a number.

    Returns:
        ``min(a, b)``, accurate to the rounding error of the operand that is larger in size.
    """
    return (a + b - absolute(a - b)) / 2


def limited(x: Node, low: Node, high: Node) -> Node:
    """Replace elements outside ``[low, high]`` by the limit they cross. 32 nodes.

    Each element is multiplied by 1 or 0 and never mixed with a limit, unlike in
    ``minimum(maximum(x, low), high)``. So the result is exact, however far outside an element is.

    Args:
        x: Operand.
        low: Lower limits, of the same shape and nowhere above ``high``.
        high: Upper limits, of the same shape.

    Returns:
        The limited tensor.
    """
    below, above = greater(low, x), greater(x, high)
    return x * (1 - (below + above)) + low * below + high * above


@composite
def clip(x: Node, low: float, high: float) -> Node:
    """Limit every element to ``[low, high]``. 36 nodes.

    Args:
        x: Operand, with the limits of :func:`absolute`.
        low: Smallest value allowed.
        high: Largest value allowed.

    Returns:
        The limited tensor. Elements inside the limits are unchanged, and the others become exactly
        ``low`` or ``high``, rounded to the dtype.

    Raises:
        ValueError: If ``low`` is not below ``high``.
    """
    require_nodes("clip", x)
    if not low < high:
        raise ValueError(f"clip: low must be below high, got {low!r} and {high!r}")
    lower, upper = (constant(limit, x.shape, dtype=x.dtype) for limit in (low, high))
    return limited(x, lower, upper)


@composite
def greater(a: Node, b: Node | float) -> Node:
    """Return 1 where ``a > b`` and 0 elsewhere. 11 nodes, or 12 when ``b`` is a number.

    The result can multiply another tensor, or be the condition of :func:`where`.

    Args:
        a: First operand.
        b: Second operand: a node of the same shape, or a number.

    Returns:
        A tensor of zeros and ones.
    """
    # For a sign s of -1, 0 or 1, s * (s + 1) / 2 is 0, 0 or 1.
    s = sign(a - b)
    return (s * s + s) / 2


@composite
def where(condition: Node, a: Node, b: Node) -> Node:
    """Choose between two tensors, element by element. 4 nodes.

    Args:
        condition: Zeros and ones, for example from :func:`greater`.
        a: Values where the condition is 1.
        b: Values where the condition is 0.

    Returns:
        The chosen values, accurate to the rounding error of whichever of ``a`` and ``b`` is larger
        in size. Both are always computed.
    """
    return b + condition * (a - b)


@composite
def floor(x: Node) -> Node:
    """Round down to an integer. 3 nodes.

    Args:
        x: Operand.

    Returns:
        The largest integer not above each element, as a float.
    """
    require_nodes("floor", x)
    return x - x % 1


# ------------------------------------------------------------------------------------------------
# Exponentials, logarithms and trigonometry
# ------------------------------------------------------------------------------------------------


def _power_series(x: Node, coefficients: dict[int, float]) -> Node:
    """Sum ``coefficient * x**power``, computing each power from an earlier one.

    Args:
        x: Operand.
        coefficients: Coefficient of each power, in ascending order with a constant step of 1 or 2.

    Returns:
        The sum, added up as a balanced tree.
    """
    powers = {1: x}
    if 0 in coefficients:
        powers[0] = ones(x.shape, dtype=x.dtype)
    step = 1 if {0, 1} <= coefficients.keys() else 2
    if step == 2 and max(coefficients) >= 2:
        powers[2] = x * x
    for power in coefficients:
        if power not in powers:
            powers[power] = powers[power - step] * powers[step]
    return sum_tree([powers[power] * value for power, value in coefficients.items()])


@composite
def maclaurin(function: Series, x: Node, terms: int) -> Node:
    """Approximate a function by the first terms of its power series around 0.

    This is the raw series, for building workloads with an exact number of nodes. It is accurate
    only near 0: with 8 terms, ``sin`` is good to 1e-14 at 1 but useless at 10. For correct values
    use :func:`sin`, :func:`cos`, :func:`exp` and so on.

    ``3 * terms - 1`` nodes, or ``3 * terms - 2`` for ``exp``. With a single term, 1 node for
    ``sin`` and ``sinh`` and 2 for the others, whose result is then 1 and does not depend on ``x``.

    Args:
        function: ``"sin"``, ``"cos"``, ``"sinh"``, ``"cosh"`` or ``"exp"``.
        x: Operand.
        terms: Number of terms, at least 1.

    Returns:
        The approximation.

    Raises:
        ValueError: If the function is unknown, or ``terms`` is not a positive integer or needs a
            factorial too large for a float.
    """
    if function not in _SERIES:
        raise ValueError(f"maclaurin: function must be one of {[*_SERIES]}, got {function!r}")
    if not is_integer(terms) or terms < 1:
        raise ValueError(f"maclaurin: terms must be a positive integer, got {terms!r}")
    require_nodes("maclaurin", x)
    first, step, ratio = _SERIES[function]
    if first + step * (terms - 1) > 170:
        raise ValueError(f"maclaurin: {terms} terms need a factorial too large for a float")
    powers = [first + step * index for index in range(terms)]
    return _power_series(
        x, {power: ratio**index / math.factorial(power) for index, power in enumerate(powers)}
    )


@composite
def exp(x: Node) -> Node:
    """Raise ``e`` to every element. 41 nodes.

    Uses ``exp(x) = exp(x / 64) ** 64`` with 12 terms of the series.

    Args:
        x: Operand. The relative error is about 1e-14 for ``|x| < 10``, 1e-11 at 30 and 1e-7 at 64.
            Do not go further.

    Returns:
        ``e ** x``.
    """
    return maclaurin("exp", x / 64, 12) ** 64


@composite
def log(x: Node) -> Node:
    """Take the natural logarithm. 33 nodes.

    Uses ``log(x) = 256 * log(x ** (1/256))``, where the root comes from 8 square roots and is so
    close to 1 that 6 terms of a series suffice.

    Args:
        x: Operand; every element must be positive.

    Returns:
        ``log(x)``, with an error below 1e-12 for values from 1e-12 to 1e12.
    """
    root = x
    for _ in range(8):
        root = sqrt(root)
    # log(r) = 2 * (u + u**3 / 3 + u**5 / 5 + ...) with u = (r - 1) / (r + 1).
    u = (root - 1) / (root + 1)
    return _power_series(u, {power: 1 / power for power in range(1, 12, 2)}) * 512


@composite
def power(x: Node, exponent: float) -> Node:
    """Raise to any real power. 75 nodes. For integers, ``x ** 3`` is far cheaper and exact.

    Args:
        x: Operand; every element must be positive.
        exponent: Any number.

    Returns:
        ``x ** exponent``, with the relative error of :func:`exp` at ``exponent * log(x)``.
    """
    return exp(log(x) * exponent)


def _wrapped(x: Node) -> Node:
    """Move angles into ``[-pi, pi)``, where the series are accurate. 7 nodes.

    Args:
        x: Angles in radians.

    Returns:
        Equivalent angles.
    """
    return (x + math.pi) % (2 * math.pi) - math.pi


@composite
def sin(x: Node) -> Node:
    """Take the sine. 45 nodes.

    Args:
        x: Angles in radians.

    Returns:
        ``sin(x)``, with an error of about 1e-14 for moderate angles and 1e-7 at 1e9.
    """
    return maclaurin("sin", _wrapped(x), 13)


@composite
def cos(x: Node) -> Node:
    """Take the cosine. 45 nodes.

    Args:
        x: Angles in radians.

    Returns:
        ``cos(x)``, with an error of about 1e-13 for moderate angles and 1e-7 at 1e9.
    """
    return maclaurin("cos", _wrapped(x), 13)


@composite
def sinh(x: Node) -> Node:
    """Take the hyperbolic sine. 47 nodes.

    Args:
        x: Operand, with the limits of :func:`exp`.

    Returns:
        ``sinh(x)``. The absolute error stays near 1e-14 for small ``x``, so very small results
        have few correct digits.
    """
    grown = exp(x)
    return (grown - 1 / grown) / 2


@composite
def cosh(x: Node) -> Node:
    """Take the hyperbolic cosine. 46 nodes.

    Args:
        x: Operand, with the limits of :func:`exp`.

    Returns:
        ``cosh(x)``.
    """
    grown = exp(x)
    return (grown + 1 / grown) / 2


@composite
def sigmoid(x: Node) -> Node:
    """Map to ``(0, 1)`` with the logistic function. 84 nodes.

    Args:
        x: Operand, with the limits of :func:`absolute`. It is limited to 40 first, where the
            result is 1 to 17 digits.

    Returns:
        ``1 / (1 + exp(-x))``.
    """
    return 1 / (exp(-clip(x, -40, 40)) + 1)


@composite
def tanh(x: Node) -> Node:
    """Map to ``(-1, 1)`` with the hyperbolic tangent. 89 nodes.

    Args:
        x: Operand, with the limits of :func:`sigmoid`.

    Returns:
        ``tanh(x)``.
    """
    return sigmoid(x * 2) * 2 - 1


@composite
def normal_pdf(x: Node) -> Node:
    """Evaluate the standard normal density. 80 nodes.

    Args:
        x: Operand, with the limits of :func:`absolute`. It is limited to 10 first, where the
            density is about 1e-22.

    Returns:
        ``exp(-x**2 / 2) / sqrt(2 * pi)``.
    """
    limited = clip(x, -10, 10)
    return exp(limited * limited / -2) / math.sqrt(2 * math.pi)


@composite
def normal_cdf(x: Node) -> Node:
    """Evaluate the standard normal distribution function. 123 nodes.

    Uses formula 26.2.17 of Abramowitz and Stegun, *Handbook of Mathematical Functions*.

    Args:
        x: Operand, with the limits of :func:`normal_pdf`.

    Returns:
        The probability that a standard normal variable is below ``x``, to within 7.5e-8, or about
        2e-6 for ``float32``.
    """
    size = absolute(x)
    t = 1 / (size * 0.2316419 + 1)
    tail = normal_pdf(x) * _power_series(
        t, {1: 0.319381530, 2: -0.356563782, 3: 1.781477937, 4: -1.821255978, 5: 1.330274429}
    )
    # The formula gives the tail beyond |x|. Mirror it for the elements above 0.
    return where(greater(x, 0), 1 - tail, tail)


# ------------------------------------------------------------------------------------------------
# Modular arithmetic
# ------------------------------------------------------------------------------------------------


@composite
def powmod(x: Node, exponent: int, modulus: int) -> Node:
    """Raise to an integer power modulo an integer, reducing after every multiplication.

    ``2 * m + 1`` nodes, where ``m`` is the number of nodes in ``x ** exponent``.

    Args:
        x: Operand holding integers.
        exponent: Integer of at least 0.
        modulus: Positive integer. At most 94906266, or 4097 for ``float32``: beyond that the
            products no longer fit a float exactly.

    Returns:
        ``x ** exponent % modulus``, exactly.

    Raises:
        ValueError: If the exponent is not an integer of at least 0, or the modulus is not one
            as described above.
    """
    largest = math.isqrt(2 ** _MANTISSA_BITS[x.dtype]) + 1
    if not is_number(modulus) or not 0 < modulus <= largest or modulus != int(modulus):
        raise ValueError(
            f"powmod: modulus must be an integer from 1 to {largest} for {x.dtype}, got {modulus!r}"
        )
    if is_integer(exponent) and exponent == 0:
        return ones(x.shape, dtype=x.dtype) % modulus
    return repeated_squaring(x % modulus, exponent, lambda a, b: a * b % modulus)
