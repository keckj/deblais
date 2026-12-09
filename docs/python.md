# Python API reference

Generated from the docstrings of the package. For explanations and examples,
start with [Getting started](getting-started.md) and [Concepts](concepts.md).

## Solving

The [cost and dimension table](getting-started.md#choosing-a-cost) lists
the precompiled Euclidean powers, the JIT defaults and custom formulas,
and the matrix interface.

Coordinates, masses, matrix prices, grid axes and projection labels take real scalar
values. NumPy records with a single scalar field use that field, including nested
one-field records. For multi-field records, pass the desired field explicitly,
such as `samples["height"]`. Complex, datetime and timedelta arrays require an
explicit conversion to the real quantity you intend to use. Numerical options
such as the cost exponent, mass tolerance and thread count also take real scalars.

::: deblais.solve

For fixed-mass [partial transport](partial-transport.md), use
`solve(x, y, a, b, m=amount)`. The marginals are capacities, without
normalization. For example, `m=b.sum()` fills every target when
`b.sum() <= a.sum()`, leaving surplus source mass unused. The same option
works with `solve_grid`, `wasserstein2` and `tune`;
`recipe(..., partial=True)` predicts the partial method.

For [unbalanced transport](unbalanced-transport.md) with a total variation
penalty, use `solve(x, y, a, b, unbalanced=penalty)`. The masses are not
normalized, and the plan chooses its amount: a unit moves while it costs
less than twice the penalty. The same option works with `solve_grid`,
`solve_matrix`, `solve_jit`, `wasserstein2` and `tune`;
`recipe(..., unbalanced=True)` predicts the method. A pair gives
[a penalty to each side](unbalanced-transport.md#a-penalty-for-each-side),
and `math.inf` fixes a side: `unbalanced=(0.1, math.inf)` serves every
target in full, the sources shipping more than their masses where it takes.

Between point clouds and grids, `unbalanced_type="KL"` and `"L2"` select
the [Kullback-Leibler and quadratic penalties](unbalanced-transport.md#kullback-leibler-and-quadratic-penalties),
exact as well. `unbalanced` may be a pair there too, the penalty of the
sources and the one of the targets, and `math.inf` fixes a side:

```python
plan = deblais.solve(x, y, a, b, unbalanced=(0.1, math.inf), unbalanced_type="KL")
```

All methods support partial transport without a dense cost matrix or a JIT
compiler. Automatic selection keeps the usual dimension and size thresholds:
the 1D path uses sorted Monge pricing for convex costs; multiscale solves
cluster the real points while keeping reservoirs separate; decomposition
optimizes source capacities and target shares in spatial cells, including
unused capacity. A partial plan chooses its atoms, so the auctions do not
apply to it: `auction`, `reverse_bids` and `race_auction` have no effect.
Global feasibility and dual checks certify the resulting plan. Physical
distances use the original coordinates throughout: the clouds are not
independently centered. Atoms without capacity are left out of the solve,
and their potentials completed afterwards.
Unit prices follow the [matrix solver's numeric range](dense-costs.md#numeric-range-of-unit-costs).
PyTorch supports position, capacity and transported-mass gradients; higher
position derivatives hold the shipments fixed.

::: deblais.symbols

::: deblais.solve_jit

The JIT kernel receives the original coordinates as float64. Both the custom
and default JIT costs use double-precision pricing over the full support.
W₂ centering, float32 filtering and bounding-box pruning belong to the
balanced geometric `solve` path. The JIT path uses the network simplex arc pool and
parallel row pricing. [Generate and cache a cost with SymPy or Symox](symbolic-costs.md)

::: deblais.solve_matrix

[Dense GPU example](dense-costs.md) · [Three allowed routes in SciPy CSR](sparse-costs.md)

::: deblais.solve_grid

::: deblais.wasserstein2

## The result

::: deblais.Plan

## Automatic mode, tuning and runtime

::: deblais.recipe

::: deblais.tune

::: deblais.clear_jit_cache

::: deblais.openmp_info

## Constants

- `deblais.__version__`: version of the package.
- `deblais.max_dim`: largest dimension of the points the compiled module
  accepts through `solve` (8 in the wheels; `DEBLAIS_PYTHON_MAX_DIM` when building from
  source).
