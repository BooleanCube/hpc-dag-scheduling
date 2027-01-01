"""Numeric tests for the nine quant workloads, each against an independent NumPy calculation.

Every workload is built small, evaluated with the NumPy interpreter, and compared with a reference
written straight from the formula: plain loops, unblocked matrices, and explicit inverses, sharing
no code with the builder. The random inputs are read back from the evaluated graph by node name, so
the reference sees exactly the data the graph used.

``test_workloads.py`` covers the full-size scripts; nothing here builds them at full size except
the seed check, which needs the real node list but evaluates nothing.
"""

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from numpy_engine import evaluate

from frontend import Graph

Array = npt.NDArray[Any]
Env = dict[str, Array]

WORKLOADS = Path(__file__).resolve().parents[2] / "workloads"
RTOL = 1e-9

SMALL: dict[str, dict[str, Any]] = {
    "quant_covariance_001": {
        "blocks": 5,
        "rows": 12,
        "assets": 7,
        "half_lives": (2, 4),
        "factors": 3,
        "factor_rows": 20,
    },
    "quant_xsection_001": {"dates": 6, "assets": 30, "factors": 4},
    "quant_signals_001": {"rows": 50, "assets": 21, "date_parts": 3, "asset_parts": 2},
    "quant_ridge_sweep_001": {
        "blocks": 5,
        "rows": 30,
        "features": 6,
        "train_blocks": 3,
        "penalties": (0.1, 10.0, 1000.0),
    },
    "quant_cholesky_001": {"tiles": 4, "tile_size": 5, "rows": 60},
    "quant_montecarlo_var_001": {"blocks": 4, "paths": 75, "assets": 6, "history": 40},
    "quant_pca_001": {"blocks": 3, "rows": 80, "assets": 24, "basis": 8, "iterations": 4},
    "quant_kalman_001": {"filters": 3, "steps": 5, "state_size": 6, "obs_size": 2},
    "quant_research_day_001": {"rows": 128, "assets": 24, "rebalance": 8},
}


@cache
def load(name: str) -> ModuleType:
    """Import a workload script without running its ``emit`` call.

    Args:
        name: Script stem.

    Returns:
        The imported module.
    """
    spec = importlib.util.spec_from_file_location(name, WORKLOADS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_document(name: str) -> dict[str, Any]:
    """Serialize the small version of a workload.

    Args:
        name: Script stem.

    Returns:
        The serialized document.
    """
    graph: Graph = load(name).build(**SMALL[name])
    return graph.serialize(include_timestamp=False)


@cache
def evaluated(name: str) -> tuple[Env, list[Array]]:
    """Evaluate the small version of a workload.

    Args:
        name: Script stem.

    Returns:
        Every node's value by ID, and the output values in order.
    """
    document = small_document(name)
    env = evaluate(document, {})
    return env, [env[key] for key in document["outputs"]]


def close(got: Array, expected: Any, rtol: float = RTOL) -> None:
    """Assert equal shape and agreement relative to the largest expected element.

    Args:
        got: Value from the graph.
        expected: Reference value.
        rtol: Relative tolerance.
    """
    reference = np.asarray(expected)
    assert got.shape == reference.shape
    assert np.max(np.abs(got - reference)) <= rtol * np.max(np.abs(reference))


# --------------------------------------------------------------------------------------------
# Reference pieces for the two signal workloads
# --------------------------------------------------------------------------------------------


def ref_rank(panel: Array) -> Array:
    """Rank each row by counting, for every element, the elements that sort before it."""
    out = np.empty_like(panel)
    for t, row in enumerate(panel):
        for i, value in enumerate(row):
            before = np.sum(row < value) + np.sum(row[:i] == value)
            out[t, i] = before / (len(row) - 1)
    return out


def ref_rolling_corr(x: Array, y: Array, window: int) -> Array:
    """Correlate each trailing window; rows without a full window are NaN."""
    out = np.full_like(x, np.nan)
    for t in range(window - 1, len(x)):
        a, b = x[t - window + 1 : t + 1], y[t - window + 1 : t + 1]
        top = window * (a * b).sum(axis=0) - a.sum(axis=0) * b.sum(axis=0)
        var_a = window * (a * a).sum(axis=0) - a.sum(axis=0) ** 2
        var_b = window * (b * b).sum(axis=0) - b.sum(axis=0) ** 2
        out[t] = top / np.sqrt(var_a * var_b + 1e-12)
    return out


def ref_signal(fields: list[Array], signal: Any) -> Array:
    """Compute one signal on unblocked panels; undefined dates are NaN."""
    x, y = ref_rank(fields[signal.p]), ref_rank(fields[signal.q])
    correlated = ref_rolling_corr(x, y, signal.window)
    source = fields[signal.r]
    change = np.full_like(source, np.nan)
    change[signal.lag :] = source[signal.lag :] - source[: -signal.lag]
    first = max(signal.window - 1, signal.lag)
    out: Array = np.full_like(source, np.nan)
    out[first:] = ref_rank(correlated[first:]) - ref_rank(change[first:])
    return out


def stacked(env: Env, prefix: str) -> Array:
    """Stack the blocks named ``<prefix>_0``, ``<prefix>_1``, ... along axis 0."""
    blocks: list[Array] = []
    while f"{prefix}_{len(blocks)}" in env:
        blocks.append(env[f"{prefix}_{len(blocks)}"])
    return np.concatenate(blocks)


# --------------------------------------------------------------------------------------------
# One numeric test per workload
# --------------------------------------------------------------------------------------------


def test_covariance() -> None:
    size = SMALL["quant_covariance_001"]
    env, outputs = evaluated("quant_covariance_001")
    x = stacked(env, "x")
    age = size["blocks"] - 1 - np.repeat(np.arange(size["blocks"]), size["rows"])
    f = env["factor_returns"]
    b = env["exposures"]
    model = b @ (f.T @ f / len(f)) @ b.T + 0.5 * np.eye(size["assets"])
    assert len(outputs) == len(size["half_lives"])
    for half_life, got in zip(size["half_lives"], outputs, strict=True):
        weights = 0.5 ** (age / half_life)
        sample = (x * weights[:, None]).T @ x / weights.sum()
        close(got, 0.5 * sample + 0.5 * model)


def test_xsection() -> None:
    size = SMALL["quant_xsection_001"]
    env, (got,) = evaluated("quant_xsection_001")
    total = np.zeros((size["factors"], size["factors"]))
    for d in range(size["dates"]):
        b, w, r = env[f"b_{d}"], np.diag(env[f"w_{d}"][:, 0]), env[f"r_{d}"]
        f = np.linalg.inv(b.T @ w @ b + 1e-6 * np.eye(size["factors"])) @ b.T @ w @ r
        total += f @ f.T
    close(got, total / size["dates"])


def test_signals() -> None:
    module = load("quant_signals_001")
    env, outputs = evaluated("quant_signals_001")
    fields = [stacked(env, f"field_{f}") for f in range(4)]
    average = np.mean([ref_signal(fields, s) for s in module.SIGNALS], axis=0)
    defined = average[19:]
    assert np.all(np.isfinite(defined)) and np.all(np.isnan(average[18]))
    close(np.concatenate(outputs), defined)


def test_signals_parameters_match_the_specification() -> None:
    signals = load("quant_signals_001").SIGNALS
    assert len(signals) == 8
    assert {s.window for s in signals} == {5, 10, 20}
    assert {s.lag for s in signals} == {1, 2, 3, 4, 5}
    assert len(set(signals)) == 8


def test_ridge_sweep() -> None:
    size = SMALL["quant_ridge_sweep_001"]
    env, (got,) = evaluated("quant_ridge_sweep_001")
    train, rows = size["train_blocks"], size["rows"]
    x = stacked(env, "x")
    y = x @ (0.1 * env["beta"]) + stacked(env, "noise")
    expected = []
    for penalty in size["penalties"]:
        scores = []
        for test in range(train, size["blocks"]):
            fit = slice((test - train) * rows, test * rows)
            held_out = slice(test * rows, (test + 1) * rows)
            system = x[fit].T @ x[fit] + penalty * np.eye(size["features"])
            beta = np.linalg.solve(system, x[fit].T @ y[fit])
            scores.append(np.corrcoef((x[held_out] @ beta)[:, 0], y[held_out][:, 0])[0, 1])
        expected.append([np.mean(scores)])
    close(got, expected)


def test_cholesky() -> None:
    env, (got,) = evaluated("quant_cholesky_001")
    tiles = SMALL["quant_cholesky_001"]["tiles"]
    x = np.hstack([env[f"x_{i}"] for i in range(tiles)])
    covariance = x.T @ x / len(x) + 0.1 * np.eye(x.shape[1])
    close(got, np.linalg.solve(covariance, stacked(env, "mu")))


@pytest.mark.parametrize("tiles", [2, 3, 5, 8])
def test_cholesky_factorization_task_count(tiles: int) -> None:
    graph = load("quant_cholesky_001").build(tiles=tiles, tile_size=2, rows=4)
    ops = Counter(n.op for n in graph.nodes() if (n.label or "").startswith("factor"))
    assert set(ops) <= {"cholesky", "solve_triangular", "dot_product"}
    assert sum(ops.values()) == tiles * (tiles + 1) * (tiles + 2) // 6
    # No factorization work hides outside the label: one Cholesky per tile row, and the
    # substitutions add two solves per row.
    every = Counter(n.op for n in graph.nodes())
    assert every["cholesky"] == ops["cholesky"] == tiles
    assert every["solve_triangular"] == ops["solve_triangular"] + 2 * tiles


def test_montecarlo_var() -> None:
    env, (value_at_risk, shortfall) = evaluated("quant_montecarlo_var_001")
    history = env["history"]
    n = history.shape[1]
    lower = np.linalg.cholesky(history.T @ history / len(history) + 0.01 * np.eye(n))
    pnl = np.array(
        [
            move @ env["delta"] + 0.5 * move @ (0.05 * env["gamma"]) @ move
            for move in (0.01 * lower @ z for z in stacked(env, "z"))
        ]
    )
    close(value_at_risk, [-np.quantile(pnl, 0.01)])
    worst = sorted(pnl)[: len(pnl) // 100]
    assert len(worst) == 3
    close(shortfall, -np.mean(worst))
    assert shortfall >= value_at_risk[0]


def test_pca() -> None:
    env, (got,) = evaluated("quant_pca_001")
    x = stacked(env, "scores") @ env["loadings"] + stacked(env, "noise")
    leading = np.linalg.eigvalsh(got)[::-1][:4]
    expected = np.linalg.eigvalsh(x.T @ x)[::-1][:4]
    assert np.allclose(leading, expected, rtol=1e-6, atol=0)


def test_kalman() -> None:
    size = SMALL["quant_kalman_001"]
    env, (got,) = evaluated("quant_kalman_001")
    n, m = size["state_size"], size["obs_size"]
    finals = []
    for f in range(size["filters"]):
        h = env[f"h_{f}"]
        state, cov = np.zeros((n, 1)), np.eye(n)
        for t in range(size["steps"]):
            state = 0.98 * state
            cov = 0.98**2 * cov + 0.01 * np.eye(n)
            # Information form: a different route to the same posterior as gain and Joseph form.
            posterior = np.linalg.inv(np.linalg.inv(cov) + h.T @ h / 0.5)
            state = posterior @ (np.linalg.inv(cov) @ state + h.T @ env[f"z_{f}_{t}"] / 0.5)
            cov = posterior
        assert m == h.shape[0]
        finals.append(state)
    close(got, np.hstack(finals))


def research_reference(env: Env, size: dict[str, Any]) -> tuple[dict[int, Array], Array]:
    """Run the research pipeline on unblocked panels, one date at a time.

    Args:
        env: Evaluated graph, read only for its random inputs.
        size: Build arguments.

    Returns:
        Holdings by trade date, and the profit column.
    """
    module = load("quant_research_day_001")
    returns = 0.01 * (stacked(env, "scores") @ env["loadings"] + stacked(env, "noise"))
    fields = [stacked(env, f"field_{f}") for f in range(3)] + [returns]
    signals = [ref_signal(fields, s) for s in module.SIGNALS]
    rows, assets = returns.shape
    half = rows // 2

    features, targets = [], []
    for t in range(19, half - 1):
        features.append(np.column_stack([s[t] for s in signals]))
        targets.append(returns[t + 1])
    design, target = np.vstack(features), np.concatenate(targets)
    weights = np.linalg.solve(design.T @ design + np.eye(6), design.T @ target)

    risk = returns[:half].T @ returns[:half] / half + 1e-4 * np.eye(assets)
    held = np.zeros(assets)
    holdings, profits = {}, []
    for date in range(half, rows, size["rebalance"]):
        forecast = np.column_stack([s[date - 1] for s in signals]) @ weights
        new = 0.9 * held + 0.1 * np.linalg.solve(risk, forecast)
        cost = 0.001 * np.sum(np.sqrt((new - held) ** 2 + 1e-12))
        profits.append([new @ returns[date] - cost])
        holdings[date] = new[:, None]
        held = new
    return holdings, np.array(profits)


def test_research_day() -> None:
    size = SMALL["quant_research_day_001"]
    env, (got,) = evaluated("quant_research_day_001")
    holdings, profits = research_reference(env, size)
    assert len(holdings) == 8
    for date, expected in holdings.items():
        close(env[f"holdings_{date}"], expected)
    close(got, profits)


@pytest.mark.parametrize("after", [63, 64, 71, 72, 95, 96, 120])
def test_research_day_has_no_look_ahead(after: int) -> None:
    """Rewriting every return after a date must leave holdings up to that date untouched."""
    size = SMALL["quant_research_day_001"]
    document = small_document("quant_research_day_001")
    env, _ = evaluated("quant_research_day_001")
    block = size["rows"] // 4
    changed: Env = {}
    for d in range(4):
        noise = env[f"noise_{d}"].copy()
        dates = np.arange(d * block, (d + 1) * block)
        rewritten = np.random.default_rng(999 + d).standard_normal(noise.shape) * 5.0
        noise[dates > after] = rewritten[dates > after]
        changed[f"noise_{d}"] = noise
    altered = evaluate(document, changed)
    trades = range(size["rows"] // 2, size["rows"], size["rebalance"])
    for date in trades:
        same = np.array_equal(altered[f"holdings_{date}"], env[f"holdings_{date}"])
        # A trade on date d is decided at d - 1, so the first date it could feel is after + 2.
        if date <= after + 1:
            assert same, f"holdings on {date} used returns from after {after}"
        else:
            assert not same, f"the change after {after} never reached holdings on {date}"


def test_research_day_rejects_sizes_that_do_not_split() -> None:
    build = load("quant_research_day_001").build
    with pytest.raises(ValueError, match="date_parts"):
        build(rows=130)
    with pytest.raises(ValueError, match="date_parts"):
        build(rows=129, date_parts=3)


# --------------------------------------------------------------------------------------------
# Properties every quant workload must have
# --------------------------------------------------------------------------------------------


def test_every_quant_workload_has_a_small_version() -> None:
    assert set(SMALL) == {path.stem for path in WORKLOADS.glob("quant_*.py")}
    assert len(SMALL) == 9


def test_the_conformance_suite_picks_up_these_scripts() -> None:
    from test_workloads import WORKLOADS as COLLECTED

    assert {*SMALL, "tiny_allops_002"} <= {path.stem for path in COLLECTED}


def test_the_second_smoke_script_covers_nine_primitives(tmp_path: Path) -> None:
    target = tmp_path / "smoke.json"
    script = WORKLOADS / "tiny_allops_002.py"
    subprocess.run([sys.executable, str(script), str(target)], check=True, timeout=60)
    document = json.loads(target.read_text(encoding="utf-8"))
    assert {
        "transpose",
        "divide",
        "sqrt",
        "cholesky",
        "solve_triangular",
        "slice",
        "concat",
        "sort",
        "pct_rank",
    } <= {node["op"] for node in document["nodes"]}
    assert "eye" in {node.get("distribution") for node in document["nodes"]}
    env = evaluate(document, {})
    assert all(np.all(np.isfinite(value)) for value in env.values())
    system = env["x"].T @ env["x"] + np.eye(4)
    solution, ordered, ranks = (env[key] for key in document["outputs"])
    close(solution, np.linalg.solve(system, env["b"]))
    normalized = env["x"] / np.sqrt(env["x"] ** 2 + 1)
    rotated = np.vstack([normalized[3:], normalized[:3]])
    close(ordered, np.sort(rotated, axis=0))
    close(ranks, ref_rank(rotated))


@pytest.mark.parametrize("name", SMALL)
def test_every_value_is_finite(name: str) -> None:
    env, _ = evaluated(name)
    for key, value in env.items():
        assert np.all(np.isfinite(value)), key


@pytest.mark.parametrize("name", SMALL)
def test_random_inputs_have_distinct_seeds_in_their_own_range(name: str) -> None:
    """Checked at full size: small builds use fewer blocks and could miss a collision."""
    seeds = [
        node["seed"]
        for node in load(name).build().serialize()["nodes"]
        if node["op"] == "init" and node["distribution"] in {"uniform", "normal"}
    ]
    assert len(seeds) == len(set(seeds))
    base = 20000 + 1000 * list(SMALL).index(name)
    assert base <= min(seeds) and max(seeds) <= base + 999
