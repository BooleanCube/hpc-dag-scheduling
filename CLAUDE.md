# HPC DAG Scheduling

A research project on **scheduling policies for math on HPC clusters**. Quant-style vector and matrix math is written in Python, exported as a DAG, and run by a C++/MPI engine on AWS. The question: which scheduling policies minimize makespan, when, why and how?

Nodes are math operations. Edges are data dependencies. **Makespan** is the time until the last node finishes, measured as wall-clock time on a real cluster.

## Repository map

| Path | What it is |
|---|---|
| `frontend/` | Python library that builds, validates and exports DAGs. Never does math |
| `workloads/` | DAG scripts: controls, scheduler traps, real-world shapes, scale extremes and quant workloads |
| `shared/dag_schema.json` | The contract between `frontend` and `engine`. Authoritative list of operations and fields |
| `engine/` | C++/MPI program that runs a DAG. Schedulers live here. `src/main.cpp` may still be a stand-in |
| `hpcctl/` | Python CLI that creates the AWS cluster, submits jobs and fetches results |

Each has details in its own README or, for `shared/`, in the schema's descriptions.

## Who does what

- **`engine/` is written by humans.** Do not write or edit engine code, including kernels, unless asked to for that specific task.
- **Scheduling research belongs to the owner.** Do not suggest, design, implement or tune scheduling policies, propose experiments, or volunteer why one policy beat another. Explaining published work when asked is fine.
- **Everything else is open:** `frontend`, validation, schema, workloads, `hpcctl`, tests, docs, and analysis of recorded results.

## Commands

Run from the repository root unless a `cd` is shown. Use `uv` for everything. Never call `pip` directly.

```bash
uv sync --all-packages --all-groups                       # set up

(cd frontend && uv run pytest && uv run ruff check . ../workloads && uv run ruff format . ../workloads && uv run mypy .)
(cd hpcctl   && uv run pytest && uv run ruff check . && uv run ruff format .         && uv run mypy .)

uv run python workloads/tiny_allops_001.py                # print one DAG as JSON
uv run hpcctl submit workloads/tiny_allops_001.py --validate-only    # full local check, free
```

Run the `frontend` tests after any change to `shared/`. They check everything the package writes against the schema.

**`hpcctl` spends real money.** `boot`, `deploy`, `submit` and `destroy` execute by default. Without explicit permission, use only `--validate-only` or `--dry-run`. `HPCCTL_DRY_RUN=1` forces dry-run everywhere.

## The core contract

**Only a valid DAG may reach the cluster.** Python catches every logic error. C++ handles only runtime problems: out of memory, MPI failures, malformed JSON, preemption, NaN or Inf, and data-dependent failures: a zero divisor, a negative square root, a matrix that is not positive-definite.

If the engine hits a logic error, that is a `frontend` bug.

| Exception | Raised for |
|---|---|
| `ShapeMismatchError` | Dimensions do not line up |
| `DimensionalityError` | Wrong number of dimensions, such as a cross product of matrices |
| `UninitializedNodeError` | An input node with a missing or invalid seed or shape |
| `CyclicDependencyError` | The graph has a cycle. Like duplicate node names, this is only found at serialization |
| `ValueError`, `TypeError`, `ZeroDivisionError` | Bad arguments rather than bad math |

## How `frontend` behaves

- **Lazy math, immediate checks.** `a + b` computes nothing, but a bad shape fails on that line.
- **Nodes do not belong to a graph.** `Graph([outputs], dag_id=...)` walks back from the outputs and drops anything unused.
- **Primitives and composites.** A primitive is one node and one C++ kernel. A composite is a Python function that expands into primitives and costs no C++ work. **Prefer composites.**
- **Operators for arithmetic, `x[2:5]` for slices, `.T`, and functions for everything else.** `frontend/README.md` lists every function with its exact node count. Numbers work with `+`, `-`, `*` and `/`, and on the right of `%`. Powers are whole numbers from 0: `x ** 3`. `a + 2` is 3 nodes and `a * 2` is 1.
- **No broadcasting.** Shapes must match exactly. To spread a column `w` of shape `(N, 1)` across `K` columns, use `expand(w, K, axis=1)`.
- **Inputs are seeds, not data.** `init(shape, seed=...)` is an operation that the engine runs. `zeros`, `ones`, `eye` and `constant` need no seed. Random inputs in one workload must use different seeds, or their data is identical.
- **Output is deterministic.** Use `include_timestamp=False` for byte-stable JSON.
- **`est_flops` counts operations. It is not a time.** It ignores memory bandwidth, cache and dtype.
- **`maclaurin` is a raw Taylor series**, accurate only for small inputs. `exp`, `log`, `sin` and the others reduce their argument first and state their accuracy.

## Changing things

**Add a composite:** write it in the matching module of `frontend/src/frontend/composites/`, decorate it with `@composite`, and state its exact node count in the docstring. Export it, add it to `CATALOGUE` in `frontend/tests/test_composites.py` and to the tables in `frontend/README.md`, and test its result against NumPy. Tests check the count in `CATALOGUE`, but not the ones in the docstring and README, nor that a NumPy comparison exists.

**Add a primitive:** first confirm that no composite can do the job, since each one costs a C++ kernel. Then update all of these together:

1. `shared/dag_schema.json`: the `op` enum, its fields, an `if/then` block that forbids those fields on other operations, engine semantics, and a minor version bump
2. `frontend`: `OpName`, one function in `primitives.py` with its checks, shape and cost, the export, and `SCHEMA_VERSION`
3. `frontend/tests/numpy_engine.py`, plus a rejection test for each way it can be misused
4. The operation tables in the READMEs

**Add a workload:**

- Name it `workloads/<name>_NNN.py`, with `dag_id` equal to the filename using hyphens, and give its `Graph` a `description`.
- End with one `emit(...)` call. `hpcctl` passes the output path as `sys.argv[1]`, so **scripts cannot take their own arguments**. Make a new numbered file for a new size.
- The docstring says what it measures and suggests `-n` values.
- Add it to the catalog in `workloads/README.md`. Every script in the folder is tested automatically.
- Default nodes are `c5.large` (2 vCPUs, 4 GiB). Keep live data well below that.

**Keep `README.md` current** when setup steps, architecture (mermaid diagrams) or the problem statement change.

## Python standards

- `ruff` and `mypy --strict` must pass. Lines are at most 100 characters.
- Every function has a Google-style docstring with types. Test functions are exempt.
- Test with `pytest` and keep coverage high.
- `hpcctl` must never import `frontend`. It runs workload scripts and never looks inside a DAG: checking it is entirely `frontend`'s job. Tests enforce the import rule.
- Commands that touch AWS must support `--dry-run`.
- Never weaken a check or a test just to make something pass.

## Secrets

Never commit credentials, keys, cluster addresses or `.env`. Configuration comes from environment variables. `.gitignore` blocks all JSON and YAML except the schema, CI files, `*.example.*` and `.pre-commit-config.yaml`.

## Cluster facts

- `submit -n N` starts `N + 1` MPI ranks on `N` machines. The **highest rank is the scheduler** and shares a machine with worker 0.
- The engine is run as `engine --dag <path>`. Files it writes to its working directory are downloaded by `hpcctl result <job id>`.
- Build the engine on an OS no newer than the cluster's (Ubuntu 24.04).

## Domain knowledge

**The problem.** Each node `v` has a compute time `w(v)` and an output of `s(v)` bytes. Sending an output between machines costs about `latency + s(v) / bandwidth`. Using it on the same machine is free. Finding the best schedule is NP-hard.

| Term | Meaning |
|---|---|
| `T₁` | Total work: the sum of all node times |
| `T∞` | Critical path: the longest chain of dependent node times |
| Lower bound | `max(T₁ / P, T∞)` for `P` workers. No schedule can beat it |
| Slack `σ` | `(T₁ / T∞) / P`. High means plenty of parallel work |
| CCR | Average transfer time over average compute time |
| Tile | A block of a larger matrix. Smaller tiles give more parallelism and more transfers |

**Facts that explain most results**

- Ignoring transfers, any greedy schedule is within `1 + 1/σ` of the lower bound when `σ ≥ 1`. With high slack and cheap transfers, policies barely differ.
- Matrix multiply does `O(n³)` work on `O(n²)` data, so larger tiles make transfers relatively cheaper. Elementwise work is `O(n²)` on `O(n²)` data, so its ratio never improves.
- Elementwise and rolling operations are limited by memory speed, not arithmetic.
- Adding workers, shortening tasks or removing dependencies can make a greedy schedule **slower** (Graham's anomalies). That is not necessarily a bug.
- Peak memory depends on the schedule as well as the graph.
- Large MPI messages may not progress while a worker is busy computing, even after `MPI_Isend`.
- BLAS libraries may start one thread per core in every process. Fix thread counts before timing.

**Numerical traps**

- `XᵀX` is only guaranteed positive **semi**definite. Add `λI` before Cholesky. With more assets than dates it is always singular.
- Guard denominators, for example `sqrt(var + eps)`. A constant series has zero variance.
- Parallel sums differ in the last digits when their order changes. Compare with tolerances, never bit for bit.
- Forming `XᵀX` squares the condition number of `X`.

**Quant vocabulary**

- **Panel:** a table of time by asset.
- **Time-series operation:** works down one asset's history, such as a rolling mean. Wants data split by asset.
- **Cross-sectional operation:** works across all assets on one date, such as a rank. Wants data split by date. Switching between the two forces an all-to-all exchange.
- **Signal or alpha:** a formula that tries to predict returns.
- **Factor model:** explains asset covariance with a few common drivers, `B F Bᵀ + D`.
- **Walk-forward:** refit on a rolling window and test on the period after it, to avoid using future data.
- **VaR:** the loss exceeded in a small fraction of scenarios, such as 1%.

## Reporting results

- Never invent a makespan, speedup or percentage. Every number comes from a run, a shown calculation or a cited source.
- Label numbers as measured or estimated. For measured ones, record commit, `dag_id`, scheduler, instance type, `-n` and thread count.
- Report medians over repeated runs. Run times are skewed.
- Use only public literature, original code and synthetic data. Never include an employer's code or internal details.
