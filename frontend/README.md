# frontend: write math, get a DAG

This library turns mathematics written in Python into a graph of operations that the
[engine](../engine/README.md) runs on a cluster.

- **Every node is one operation.** `init`, `a @ b` and `sqrt(x)` each create a node.
- **Edges appear by themselves.** Using a node in an operation connects the two.
- **Nothing is computed in Python, and no data is sent.** An input is a shape and a seed, and the
  engine generates its values.
- **Mistakes fail on the line that makes them.** A bad shape raises an error immediately.

**Contents:** [Quick start](#quick-start) ·
[Inputs](#inputs) ·
[Operators](#operators) ·
[Functions](#functions) ·
[Blocks](#blocks-and-parallelism) ·
[Names and labels](#names-and-labels) ·
[Graphs](#graphs-and-output) ·
[Your own functions](#writing-your-own-functions) ·
[Errors](#errors) ·
[Pitfalls](#pitfalls) ·
[Not supported](#what-the-library-cannot-express) ·
[Internals](#how-the-package-is-organized)

## Quick start

Save this as `workloads/my_first_001.py`:

```python
"""my-first-001: value a portfolio on every date. Suggested: -n 1, 2."""

from frontend import Graph, emit, init

prices = init((1000, 50), seed=1)  # 1000 dates by 50 assets
weights = init((50, 1), seed=2)
value = prices @ weights  # a node with two incoming edges

emit(Graph([value], dag_id="my-first-001", description="value of one portfolio on every date"))
```

```bash
uv run python workloads/my_first_001.py                               # print the DAG as JSON
uv run hpcctl submit workloads/my_first_001.py --validate-only        # check it, free of charge
uv run hpcctl submit workloads/my_first_001.py -n 4                   # run it on 4 machines
```

A script builds nodes, puts the results in a `Graph`, and ends with one `emit`. The tests check every
script in `workloads/`, and ask for the docstring, the description and a matching `dag_id`. Every example below
continues from these inputs:

```python
from frontend import *

x = init((1000, 50), seed=1, distribution="normal")
y = init((1000, 50), seed=2, distribution="normal")
market = init((1000, 1), seed=3, distribution="normal")
```

## Inputs

`init` creates a scalar, vector or matrix. It is an operation like any other: the engine runs it.

```python
init((1000, 50), seed=4)  # matrix, uniform between 0 and 1
init(1000, seed=5, distribution="normal")  # vector, mean 0 and variance 1
init((), seed=6)  # scalar
init((8, 8), seed=7, dtype="float32", name="small")
```

| Argument | Meaning |
| --- | --- |
| `shape` | `()` for a scalar, `n` or `(n,)` for a vector, `(rows, columns)` for a matrix. Up to 8 dimensions |
| `seed` | Integer from 0 to 2⁶⁴ − 1. The same seed and shape give the same values, so **give every input its own seed** |
| `distribution` | `"uniform"` on [0, 1), `"normal"`, `"zeros"`, `"ones"` or `"eye"` |
| `dtype` | `"float64"` or `"float32"`. Mixing them gives `float64` |
| `name` | Optional ID of the node |

Constants need no seed:

| Function | Result | Nodes |
| --- | --- | --- |
| `zeros(shape)`, `ones(shape)`, `eye(n)` | Zeros, ones, the identity matrix | 1 |
| `constant(value, shape)` | One value everywhere | 2 |

To get inputs with a realistic scale, transform them: `returns = init(..., distribution="normal") *
0.01`. For prices, use [`simulate_prices`](#pricing).

## Operators

| Expression | Meaning | Nodes |
| --- | --- | --- |
| `a + b`, `a * b`, `a / b` | Elementwise, on equal shapes | 1 |
| `a - b` | Elementwise | 2 |
| `a * 2`, `a / 2`, `-a`, `a % 2` | With a number. `%` is never negative, as in Python | 1 |
| `a + 2`, `a - 2`, `1 / a` | With a number | 3 |
| `1 - a` | With a number | 4 |
| `a ** 3` | Integer power, by repeated squaring | 2 (at most 2·log₂ n) |
| `a @ b` | Matrix product, or dot product of two vectors | 1 |
| `a.T` | Transpose of a matrix | 1 |
| `a[10:20]`, `a[:, :5]`, `a[-10:]` | Rows or columns. A slice keeps the dimension | 1 per bounded axis |

```python
spread = (x - y) / 2 + 1
recent = x[-250:, :10]  # last 250 dates of the first 10 assets
print(recent.shape)  # (250, 10)
```

**Shapes must match exactly.** There is no broadcasting between nodes. Repeat a row or column with
`expand`:

```python
active = x - expand(market, 50, axis=1)  # subtract one column from all 50
```

## Functions

All functions are imported from `frontend`. **Nodes** is the exact number added to the graph. Most
functions are built from others, so they need no new code in the engine. The docstrings describe
every argument, for example `help(rolling_corr)`.

`axis=0` runs down the rows and gives one row; `axis=1` runs across the columns and gives one column.
Results keep both dimensions.

### Primitives

One node each. These, `init` and the operators are all that the engine has to implement.

| Function | Result |
| --- | --- |
| `sqrt(x)` | Square root |
| `cross_product(a, b)` | Cross product of two vectors of 3 elements |
| `cholesky(a)` | Lower triangle `L` with `L @ L.T = a`, for a positive-definite `a` |
| `solve_triangular(l, b, transpose=False)` | Solution of `l @ x = b`, or of `l.T @ x = b` |
| `concat([a, b, ...], axis=0)` | Tensors joined together |
| `slice_axis(x, start, stop, axis=0)` | The same as `x[start:stop]`, for any axis |
| `sort(x, axis=0)` | Ascending order |
| `pct_rank(x, axis=1)` | Ranks scaled to [0, 1]; equal values share their average rank |

### Elementwise

| Function | Result | Nodes |
| --- | --- | --- |
| `absolute(x)`, `sign(x)` | Absolute value; −1, 0 or 1 | 2, 6 |
| `maximum(a, b)`, `minimum(a, b)` | Larger or smaller; `b` may be a number | 7, 8 (+3) |
| `clip(x, low, high)` | Limit to a range, exactly | 36 |
| `greater(a, b)` | 1 where `a > b`, else 0; `b` may be a number | 11 (+1) |
| `where(condition, a, b)` | Choose by a condition of zeros and ones | 4 |
| `floor(x)` | Round down | 3 |
| `exp(x)`, `log(x)` | Exponential, natural logarithm | 41, 33 |
| `power(x, p)` | Any real power of positive numbers | 75 |
| `sin(x)`, `cos(x)` | Any angle; the error grows with it, to about 1e-7 at 1e9 | 45, 45 |
| `sinh(x)`, `cosh(x)`, `tanh(x)` | Hyperbolic functions | 47, 46, 89 |
| `sigmoid(x)` | Logistic function | 84 |
| `normal_pdf(x)`, `normal_cdf(x)` | Standard normal density and distribution | 80, 123 |
| `powmod(x, n, m)` | Exact integer power modulo `m` | at most 4·log₂ n + 1 |
| `maclaurin("sin", x, terms)` | Raw power series, accurate only near 0 | 3·terms − 1, or − 2 for `exp` (from 2 terms) |

### Totals and order statistics

| Function | Result | Nodes |
| --- | --- | --- |
| `total(x, axis)`, `mean(x, axis)` | Sum and mean. Without an axis: a scalar | 2, 3 (4, 5 for a matrix) |
| `variance(x, axis)`, `std(x, axis)` | Population statistics, as in NumPy | 11, 12 |
| `center(x, axis)` | Subtract the mean | 7 |
| `largest(x, axis)`, `smallest(x, axis)` | Maximum, minimum | 2, 2 |
| `quantile(x, q, axis)`, `median(x, axis)` | Interpolated, as in NumPy | 6, 6 |
| `expand(x, length, axis)` | Repeat a row or column | 2 |
| `sum_tree([a, b, ...])` | Sum of many tensors, added in pairs so that additions can run in parallel | count − 1 |

### Linear algebra

| Function | Result | Nodes |
| --- | --- | --- |
| `gram(x)` | `x.T @ x` | 2 |
| `matpow(a, n)` | Matrix power | at most 2·log₂ n |
| `solve_spd(a, b)`, `inverse_spd(a)` | Solution and inverse, for a positive-definite `a` | 3, 4 |
| `log_det_spd(a)` | Logarithm of the determinant | 43 |
| `diagonal(a)`, `diagonal_matrix(column)`, `trace(a)` | Work with diagonals | 4, 4, 6 |
| `norm(x)` | Euclidean or Frobenius norm | 4 or 6 |
| `regress(x, y, penalty=0, weights=None)` | Least squares, ridge or weighted regression | 9 (12 weighted) |
| `qr(x)` | Orthonormal columns and an upper triangle | 6 |
| `leading_eigenvectors(a, count, seed=...)` | Eigenvectors of the largest eigenvalues of a positive-semidefinite matrix, such as a covariance | 6 per iteration + 6 |

### Time series

Rows are dates, oldest first. No result uses later rows, except those of `fourier`. `R` is the node
count of `rolling_sum`, and `D` is ⌈log₂ rows⌉.

| Function | Result | Nodes |
| --- | --- | --- |
| `delta(x, n)`, `pct_change(x, n)`, `log_returns(x, n)` | Changes over `n` rows; `n` fewer rows | 4, 6, 37 |
| `rolling_sum(x, w)`, `rolling_mean(x, w)` | Every window of `w` rows; `w − 1` fewer rows | R ≤ 5·log₂ w + 1, R + 1 |
| `rolling_var(x, w)`, `rolling_std(x, w)` | Spread within the window | 2R + 13, 2R + 17 |
| `rolling_zscore(x, w)` | Distance from the window's mean | 2R + 21 |
| `rolling_cov(x, y, w)`, `rolling_corr(x, y, w)` | Movement together | 3R + 17, 5R + 41 |
| `rolling_beta(y, x, w)` | Slope of `y` on `x` | 4R + 28 |
| `rolling_max(x, w)`, `rolling_min(x, w)` | Extremes | 9, 10 per ⌈log₂ w⌉ |
| `rolling_weighted_sum(x, weights)` | Filter or convolution | 3·count − 1 |
| `cumulative_sum(x)`, `cumulative_product(x)` | Totals so far | 5D, 5D |
| `cumulative_maximum(x)` | Highest so far | 11D |
| `decayed_sum(x, decay)` | `y[t] = decay · y[t−1] + x[t]` | 6D |
| `ewma(x, half_life)`, `ewm_volatility(r, half_life)` | Exponentially weighted mean, volatility | 12D + 2, 12D + 4 |
| `time_index(rows)` | Column 0, 1, 2, ... | 5D + 4 |
| `fourier(x)` | Real and imaginary parts, in `rows²` work | 5D + 100 |

### Panels

A panel has one row per date and one column per asset.

| Function | Result | Nodes |
| --- | --- | --- |
| `zscore(panel)` | Mean 0 and deviation 1 on every date | 18 |
| `winsorize(panel, tail)` | Extremes pulled in to a quantile | 47 |
| `neutralize(panel, exposures)` | What the exposures do not explain | 24 |
| `dollar_neutral_weights(signal)` | Positions that sum to 0 | 17 |
| `corr(x, y, axis=0)` | Correlation of matching columns, or rows | 36 |
| `information_coefficient(signal, returns)` | Spearman rank correlation on every date | 38 |

### Portfolios and risk

| Function | Result | Nodes |
| --- | --- | --- |
| `covariance(returns)`, `correlation(returns)` | Matrices over the columns | 10, 21 |
| `shrink(cov, intensity)` | Covariance pulled toward its diagonal | 5 |
| `minimum_variance_weights(cov)` | Least risky fully invested portfolio | 9 |
| `mean_variance_weights(cov, forecast)` | Best trade-off of return and risk | 4 |
| `portfolio_volatility(weights, cov)` | Standard deviation of its return | 4 |
| `sharpe_ratio(returns)` | Annualized | 17 |
| `drawdown(returns)`, `max_drawdown(returns)` | Loss since the highest value, or since the start | 16D + 17, 16D + 19 |
| `value_at_risk(profits, level)` | Loss exceeded in 1 − level of cases | 7 |
| `expected_shortfall(profits, level)` | Average of the worst cases | 5 |

### Pricing

| Function | Result | Nodes |
| --- | --- | --- |
| `black_scholes(spot, strike, volatility, ...)` | European option prices | 297 (299 for puts) |
| `black_scholes_delta(...)`, `black_scholes_vega(...)` | Sensitivities | 166, 125 |
| `simulate_prices(...)` | Geometric Brownian motion | 5·⌈log₂ steps⌉ + 47 |
| `correlated_normals(cov, rows, seed=...)` | Random rows with a given covariance | 4 |

### Example: from prices to a backtest

```python
prices = simulate_prices(
    initial=100, drift=0.05, volatility=0.2, maturity=2, steps=504, paths=50, seed=10
)
returns = pct_change(prices)  # 503 rows
momentum = zscore(rolling_mean(returns, 20))  # 484 rows
positions = dollar_neutral_weights(momentum)
profit = total(positions[:-1] * returns[-483:], axis=1)  # trade on the next day

graph = Graph([sharpe_ratio(profit), max_drawdown(profit)], dag_id="momentum-001")
```

### Example: risk

```python
cov = shrink(covariance(x * 0.01), 0.1)
weights = minimum_variance_weights(cov)
scenarios = correlated_normals(cov, 100_000, seed=11) @ weights  # one profit per scenario
loss = value_at_risk((scenarios @ ones(1)), 0.99)  # needs a vector
```

## Blocks and parallelism

One node runs on one machine. A single product of two huge matrices therefore cannot use a second
machine, however large the cluster. **To give the cluster parallel work, cut the data into blocks:**

```python
blocks = split(x, 8)  # 8 blocks of 125 rows
products = sum_tree([gram(block) for block in blocks])  # the same as gram(x)
```

It is often better to create the blocks directly, so that the whole matrix never exists:

```python
blocks = [init((125, 50), seed=100 + i, distribution="normal") for i in range(8)]
```

| Function | Result | Nodes |
| --- | --- | --- |
| `split(x, parts, axis=0)` | Blocks of nearly equal size | 1 per block |
| `split_range(length, parts)` | Their `(start, stop)` ranges | 0 |
| `reblock(blocks, ranges, axis)` | Rows to columns, or back. Every new block needs every old one | (old + 1) · new |

Time-series functions need whole columns, so split by asset for them. Functions across assets need
whole rows, so split by date. `reblock` changes from one to the other.

## Names and labels

A **name** is the ID of one node, for finding it in results. It must be unique in the graph. Unnamed
nodes get IDs such as `add_12`.

```python
risk = portfolio_volatility(weights, cov).named("risk")
```

A **label** says where a node came from, and many nodes can share it. Functions label their own nodes.
Add your own level with a block:

```python
with label("signal"):
    fast = rolling_mean(x, 5)
print(fast.label)  # signal/rolling_mean
```

## Graphs and output

`Graph(outputs, dag_id=..., description=None)` finds everything its outputs depend on. Nodes that no
output needs are left out.

| Method | Purpose |
| --- | --- |
| `graph.nodes()` | The nodes, each after its inputs |
| `graph.serialize()` | The document as a dictionary |
| `graph.to_json(path)` | The document as a file |
| `emit(graph)` | What scripts call: writes to the path given by `hpcctl`, or prints |

Pass `include_timestamp=False` to `serialize` or `to_json` for output that is identical every time.

A `Node` can be inspected: `node.shape`, `node.dtype`, `node.op`, `node.inputs`, `node.est_flops`.
`est_flops` counts arithmetic operations. It is not a time.

## Writing your own functions

A plain Python function works. Add `@composite` to label its nodes with its name:

```python
@composite
def momentum_signal(prices: Node, window: int) -> Node:
    """Rank assets by their average return over a window."""
    return pct_rank(rolling_mean(pct_change(prices), window))


signal = momentum_signal(prices, 60)
```

## Errors

| Error | Example |
| --- | --- |
| `ShapeMismatchError` | Adding (3, 4) to (4, 3) |
| `DimensionalityError` | Transposing a vector |
| `UninitializedNodeError` | `init` without a seed or with a bad shape |
| `CyclicDependencyError` | A node that depends on itself. The operators cannot produce one; it is checked when the graph is written |
| `ValueError`, `TypeError`, `ZeroDivisionError` | A bad argument, such as a window of 0 |

The first four share the base class `DagBuildError`. The message names the nodes involved.

Some errors depend on the data, so only the engine can find them: a zero divisor, the square root of a
negative number, and a matrix that is not positive-definite.

## Pitfalls

- **Do not use Python's `sum`.** It starts from the number 0 and builds a serial chain. Use
  `sum_tree`, or `total` for the elements of one tensor.
- **Two inputs with the same seed and shape hold the same data.**
- **The same expression written twice is computed twice.** Store it in a variable to share it.
- **Adding a number costs 3 nodes**, because the number must become a tensor. Multiplying costs 1.
- **`gram(x)` is not always positive-definite.** With fewer rows than columns it never is. Use
  `gram(x) + eye(n) * 0.01`, or `regress` with a `penalty`.
- **Guard your own divisions**: `a / sqrt(variance + 1e-12)`. Library functions with an `epsilon`
  argument already do this.
- **Very small or large data needs a different `epsilon`.** The default, 1e-12, is added to variances,
  so it suits data that varies by about 1e-4 or more. Multiply smaller data first, or results shrink
  toward 0 without an error. Raise `epsilon` for data that spreads over thousands, and for `float32`.
- **`float32` has about 7 digits**, and `exp`, `log` and what is built on them lose one or two. For
  `float32` prices, `pct_change` is far more accurate than `log_returns`.
- **Inputs must stay below about 1e150** in size (1e18 for `float32`) for `absolute` and everything
  that compares values, such as `clip`, `greater` and `sigmoid`, because they square their input.
- **`x ** 0` is a constant**, so `x` disappears from the graph.
- **`exp` loses accuracy** beyond about ±30: its relative error is 3e-7 at ±64 and 1e-4 at ±100, and
  soon after that the result is useless.
- **NumPy arrays cannot be mixed with nodes.** Inputs are seeds, not data.

## What the library cannot express

These need an engine operation that does not exist: reading real data, integers and strings, indexing
by computed positions, a fast Fourier transform, eigenvalues of non-symmetric matrices, and loops
whose length depends on the data. The number of steps is always fixed when the graph is built.

## How the package is organized

| Module | Contents |
| --- | --- |
| `node.py` | `Node`, its operators, and labels |
| `primitives.py` | The 16 operations of the engine: their checks, shapes and costs |
| `composites/` | Everything built from them, one module per topic |
| `graph.py`, `emit.py` | Collecting, ordering and writing nodes |
| `dtypes.py`, `exceptions.py` | Types and errors |

The tests run every function through a small NumPy version of the engine, `tests/numpy_engine.py`, and
compare the results with NumPy. The examples in this guide are tests too.

```bash
cd frontend
uv run pytest && uv run ruff check . ../workloads && uv run ruff format . ../workloads && uv run mypy .
```
