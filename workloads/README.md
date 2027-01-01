# /workloads — the scheduler benchmark suite

Thirty-eight DAG workloads, written against the [`/frontend`](../frontend/README.md) builder, that
exercise the MPI engine's scheduler across graph sizes, tensor sizes, dtypes, and dependency
shapes. The suite is built to be **fair but unforgiving**: it contains control cases where
naive policies (round-robin, locality-greedy, FIFO) are *supposed* to win, and adversarial
cases constructed so that each naive policy loses for a reason the case's docstring names.
A scheduler cannot get lucky across the whole suite.

Every workload is a self-contained script. Submit one directly — `hpcctl` compiles it for you:

```bash
uv run hpcctl submit workloads/wide_skewed_001.py -n 4
```

or compile it standalone: `uv run python workloads/wide_skewed_001.py > dag.json`. Each script's
docstring states what it measures, why naive schedulers fail (or are expected to win), and
the suggested `-n` sweep. The `dag_id` always matches the filename (underscores → hyphens),
so traces, Slurm logs, and `results/<job id>/` artifacts correlate by name.

## Catalog

### Controls and micro-benchmarks (naive schedulers should tie or win here)

| Workload | Graph | Tensors | Measures |
| ---- | ----- | ------- | -------- |
| `tiny_allops_001` | 10 nodes | (8,8), (3,) | smoke test: arithmetic and products, mixed dtypes |
| `tiny_allops_002` | 19 nodes | (6,4), (4,4) | smoke test: linear algebra, layout and ordering, and `eye` |
| `micro_chain_001` | 13 nodes | (16,) | serial chain: per-node + MPI overhead floor |
| `micro_fanout_001` | 48 nodes | (64,) | fan-out placement, small-message reduction |
| `wide_uniform_001` | 191 nodes | (128,128) | uniform independent chains — round-robin's best case |
| `montecarlo_paths_001` | 384 nodes | (8192,) | 24 identical paths: the fairness yardstick |
| `straggler_tail_001` | 85 nodes | (512,512) | 17 equal tasks: makespan bound is exactly ceil(17/n) |

### Adversarial traps (each one defeats a specific naive policy)

| Workload | Defeats | How |
| ---- | ------- | --- |
| `wide_skewed_001` | cost-blind balancing | independent chains spanning ~260,000x in cost |
| `trap_critical_path_001` | greedy ready-first | expensive 8-deep spine under 40 cheap distractors |
| `trap_locality_001` | locality-greedy | 8x8 all-to-all shuffle; no placement is local |
| `trap_roundrobin_001` | index-mod-N assignment | heavy/light interleaved so parity classes collide |
| `imbalanced_diamond_001` | FIFO / no upward-rank | diamond arms differing 12x in depth |
| `butterfly_shuffle_001` | static clustering | FFT butterflies re-pair lanes every stage |
| `dtype_cost_skew_001` | shape-only cost models | identical shapes, half float32 half float64 |
| `nbody_lite_001` | eager distribution | 127 ops on 24-byte tensors; any transfer is a loss |

### Real-world shapes

| Workload | Analogue | Structure |
| ---- | -------- | --------- |
| `mlp_forward_001` | model inference | sequential layers with small activation subgraphs |
| `mlp_ensemble_001` | deep ensembles / serving | 6 heavy pipelines off one shared input |
| `poly_features_001` | feature engineering | shared source, branches of unequal cost |
| `fourier_approx_001` | signal processing | 8 medium harmonic subgraphs + weighted reduce |
| `markov_power_001` | Markov steady-state | strictly sequential matpow chains (scaling floor) |
| `pagerank_lite_001` | PageRank / iterative solvers | 12 iterations against one hot 32 MiB matrix |
| `powmod_residue_001` | modular exponentiation | 12 unsplittable serial powmod lanes |
| `fork_join_ladder_001` | BSP / training steps | 6 fork-join stages; stragglers compound |
| `reduction_tree_001` | distributed aggregation | 64-leaf tournament, width halves per level |
| `wavefront_grid_001` | DP alignment / LU panels | 10x10 lattice, parallelism ramps 1..10..1 |

### Scale extremes (compare runtimes across `-n` and against each other)

| Workload | Corner | Shape |
| ---- | ------ | ----- |
| `xl_dense_chain_001` | few nodes, huge matrices | 8 nodes, (2048,2048), 32 MiB operands |
| `xl_vector_stream_001` | few nodes, huge vectors | 8 bandwidth-bound 16 MiB streams |
| `xs_swarm_001` | huge graph, tiny data | 1399 nodes of (4,) vectors |
| `grand_mixed_001` | everything at once | spine + cloud + wavefront + late series, 330 nodes |

### Quant workloads

Calculations from quantitative research, split into blocks so that the parallelism is visible in the
graph. Flops are the sum of the `est_flops` hints: an operation count, not a time.

| Workload | Represents | Structure | Nodes | Est. flops |
| ---- | ---------- | --------- | ----- | ---------- |
| `quant_covariance_001` | covariance at four half-lives | shared products, then overlapping reductions of full-size matrices | 192 | 3.5e10 |
| `quant_xsection_001` | daily cross-sectional regressions | hundreds of independent tiny pipelines, then one gather | 3,335 | 5.9e8 |
| `quant_signals_001` | a library of formulaic signals | irregular, high fan-out, repeated all-to-all exchanges | 4,092 | 4.3e8 |
| `quant_ridge_sweep_001` | walk-forward ridge regression | large shared hubs feeding many solves | 1,155 | 1.3e10 |
| `quant_cholesky_001` | a tiled mean-variance solve | wide early, narrow late, with a long critical path | 607 | 2.3e10 |
| `quant_montecarlo_var_001` | portfolio loss simulation | one broadcast, wide independent work, one gather and a global sort | 313 | 3.5e10 |
| `quant_pca_001` | statistical factors | wide phases separated by narrow synchronization points | 324 | 1.0e10 |
| `quant_kalman_001` | a bank of Kalman filters | long independent chains of tiny tasks | 5,108 | 6.2e7 |
| `quant_research_day_001` | the whole pipeline, fields to profit | phases with different shapes, ending in a sequential chain | 3,696 | 3.0e8 |

Each of these scripts defines `build(...)`, whose default arguments are the full size, and calls
`emit(build())` only when run as a script. `frontend/tests/test_quant_workloads.py` uses that to
build small versions and compare them with independent NumPy calculations.

## Reading the results

- **Ideal-bound cases** (`straggler_tail_001`, `wide_uniform_001`, `montecarlo_paths_001`)
  have computable optimal makespans — report measured/ideal ratios, not raw seconds.
- **Floor cases** (`micro_chain_001`, `xl_dense_chain_001`) must be flat across `-n`; any slope is
  scheduler-inflicted overhead. `markov_power_001` has two chains, so it must be flat from `-n 2`.
- **Trap cases** are diagnosed by *contrast* with their control twin: `wide_skewed_001` vs
  `wide_uniform_001` probes cost-awareness; `trap_roundrobin_001` at `-n 2` vs `-n 3`
  isolates index-based assignment; `dtype_cost_skew_001` isolates dtype-blind cost models.
- Every case is bit-deterministic (fixed seeds), so runtime differences between runs of the
  same case at the same `-n` are noise + scheduling, never workload variance.

## Conformance

`frontend/tests/test_workloads.py` compiles every script exactly the way `hpcctl submit` does and
validates the output against [`/shared/dag_schema.json`](../shared/dag_schema.json); it also
pins the suite at ≥ 20 workloads and the `dag_id`-matches-filename convention.
