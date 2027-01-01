"""Option prices and simulated market paths."""

import math
from typing import Literal

from frontend.composites.elementwise import exp, log, normal_cdf, normal_pdf
from frontend.composites.timeseries import cumulative_sum
from frontend.node import Node, composite
from frontend.primitives import cholesky, init


def _d1(spot: Node, strike: Node, volatility: Node, rate: float, maturity: float) -> Node:
    """Compute the ``d1`` term of the Black-Scholes formula. 41 nodes.

    Args:
        spot: Current prices.
        strike: Strike prices.
        volatility: Annual volatilities.
        rate: Annual interest rate.
        maturity: Years to expiry.

    Returns:
        ``(log(spot / strike) + (rate + volatility**2 / 2) * maturity) / (volatility * sqrt(T))``.

    Raises:
        ValueError: If ``maturity`` is not positive.
    """
    if not maturity > 0:
        raise ValueError(f"maturity must be positive, got {maturity!r}")
    drift = (volatility * volatility / 2 + rate) * maturity
    return (log(spot / strike) + drift) / (volatility * math.sqrt(maturity))


@composite
def black_scholes(
    spot: Node,
    strike: Node,
    volatility: Node,
    *,
    rate: float,
    maturity: float,
    kind: Literal["call", "put"] = "call",
) -> Node:
    """Price European options with the Black-Scholes formula. 267 nodes, or 269 for puts.

    Args:
        spot: Current prices, positive.
        strike: Strike prices, of the same shape.
        volatility: Annual volatilities, of the same shape and positive.
        rate: Annual interest rate, continuously compounded.
        maturity: Years to expiry.
        kind: ``"call"`` or ``"put"``.

    Returns:
        The prices, to within about 3e-7 of the spot price, or 3e-6 for ``float32``.

    Raises:
        ShapeMismatchError: If the shapes differ.
        ValueError: If ``maturity`` is not positive or ``kind`` is unknown.
    """
    if kind not in ("call", "put"):
        raise ValueError(f"black_scholes: kind must be 'call' or 'put', got {kind!r}")
    d1 = _d1(spot, strike, volatility, rate, maturity)
    d2 = d1 - volatility * math.sqrt(maturity)
    discounted = strike * math.exp(-rate * maturity)
    if kind == "call":
        return spot * normal_cdf(d1) - discounted * normal_cdf(d2)
    return discounted * normal_cdf(-d2) - spot * normal_cdf(-d1)


@composite
def black_scholes_delta(
    spot: Node, strike: Node, volatility: Node, *, rate: float, maturity: float
) -> Node:
    """Compute how much a call's price moves per unit of spot price. 151 nodes.

    A put's delta is this minus 1.

    Args:
        spot: Current prices, positive.
        strike: Strike prices, of the same shape.
        volatility: Annual volatilities, of the same shape and positive.
        rate: Annual interest rate, continuously compounded.
        maturity: Years to expiry.

    Returns:
        The deltas, between 0 and 1.

    Raises:
        ShapeMismatchError: If the shapes differ.
        ValueError: If ``maturity`` is not positive.
    """
    return normal_cdf(_d1(spot, strike, volatility, rate, maturity))


@composite
def black_scholes_vega(
    spot: Node, strike: Node, volatility: Node, *, rate: float, maturity: float
) -> Node:
    """Compute how much an option's price moves per unit of volatility. 110 nodes.

    Args:
        spot: Current prices, positive.
        strike: Strike prices, of the same shape.
        volatility: Annual volatilities, of the same shape and positive.
        rate: Annual interest rate, continuously compounded.
        maturity: Years to expiry.

    Returns:
        The vegas, the same for calls and puts. Divide by 100 for one percentage point.

    Raises:
        ShapeMismatchError: If the shapes differ.
        ValueError: If ``maturity`` is not positive.
    """
    d1 = _d1(spot, strike, volatility, rate, maturity)
    return spot * normal_pdf(d1) * math.sqrt(maturity)


@composite
def simulate_prices(
    *,
    initial: float,
    drift: float,
    volatility: float,
    maturity: float,
    steps: int,
    paths: int,
    seed: int,
) -> Node:
    """Simulate prices that follow geometric Brownian motion.

    ``5 * ceil(log2(steps)) + 47`` nodes.

    Args:
        initial: Starting price.
        drift: Annual drift. Use the interest rate to price options.
        volatility: Annual volatility.
        maturity: Years simulated.
        steps: Time steps.
        paths: Independent paths.
        seed: Seed of the random shocks. For more paths than fit one machine, call this several
            times with different seeds.

    Returns:
        A matrix of shape ``(steps, paths)`` whose last row holds the final prices.
    """
    dt = maturity / steps
    shocks = init((steps, paths), seed=seed, distribution="normal")
    moves = shocks * (volatility * math.sqrt(dt)) + (drift - volatility**2 / 2) * dt
    return exp(cumulative_sum(moves)) * initial


@composite
def correlated_normals(cov: Node, rows: int, *, seed: int) -> Node:
    """Draw random rows with a given covariance and mean 0. 4 nodes.

    Args:
        cov: Positive-definite matrix of shape ``(assets, assets)``.
        rows: Number of draws.
        seed: Seed of the random draws.

    Returns:
        A matrix of shape ``(rows, assets)``.

    Raises:
        DimensionalityError: If ``cov`` is not a matrix.
        ShapeMismatchError: If ``cov`` is not square.
        ValueError: If ``cov`` is a random input, which is not positive-definite.
    """
    lower = cholesky(cov)
    draws = init((rows, cov.shape[0]), seed=seed, distribution="normal", dtype=cov.dtype)
    return draws @ lower.T
