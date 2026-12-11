# Python API reference

Generated from the docstrings of the package. For explanations and examples,
start with [Getting started](getting-started.md) and [Concepts](concepts.md).

## The interface at a glance

| Problem | Call |
|---|---|
| Balanced transport: the two sides have the same mass | `deblais.solve(x, y, a, b)` |
| [Partial transport](partial-transport.md): a prescribed mass | `deblais.solve(x, y, a, b, mass=amount)` |
| [Unbalanced transport](unbalanced-transport.md): the marginals pay to differ from the masses | `deblais.unbalanced.solve(x, y, a, b, penalty)` |

Each of the three exists between point clouds (`solve`), between grids (`solve_grid`) and on a
table of costs (`solve_matrix`). The penalty of an unbalanced solve is an object:
`deblais.TV(weight)`, `deblais.KL(weight)`, `deblais.L2(weight)`, a divergence of your own
`deblais.Divergence(function, weight)`, or `deblais.Fixed()` for a side that keeps its masses.
One penalty holds for both sides, two give the sources theirs and the targets theirs:

```python
import deblais

plan = deblais.solve(x, y, a, b)                                               # balanced
plan = deblais.solve(x, y, a, b, mass=0.5)                                     # partial
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1))                   # unbalanced
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1), deblais.Fixed())  # the targets keep their masses
```

Everything that tunes the solver without changing the problem is a field of
[`deblais.Options`](#options), passed as `options=`:

```python
plan = deblais.solve(x, y, a, b, options=deblais.Options(threads=8, flows="integer"))
```

Coordinates, masses, matrix prices, grid axes and projection labels take real scalar
values. NumPy records with a single scalar field use that field, including nested
one-field records. For multi-field records, pass the desired field explicitly,
such as `samples["height"]`. Complex, datetime and timedelta arrays require an
explicit conversion to the real quantity you intend to use. Numerical options
such as the cost exponent, mass tolerance and thread count also take real scalars.

## Balanced and partial transport

The [cost and dimension table](getting-started.md#choosing-a-cost) lists
the precompiled Euclidean powers, the compiled costs of your own and the matrix interface.

::: deblais.solve

For fixed-mass [partial transport](partial-transport.md), the marginals are capacities,
without normalization. For example, `mass=b.sum()` fills every target when
`b.sum() <= a.sum()`, leaving surplus source mass unused. The same argument
works with `solve_grid`, `solve_matrix`, `wasserstein2` and `tune`;
`recipe(..., partial=True)` predicts the partial method.

All methods support partial transport without a dense cost matrix or a JIT
compiler. Automatic selection keeps the usual dimension and size thresholds:
the 1D path uses sorted Monge pricing for convex costs; multiscale solves
cluster the real points while keeping reservoirs separate; decomposition
optimizes source capacities and target shares in spatial cells, including
unused capacity. A partial plan chooses its atoms, so the auctions do not
apply to it: the options `auction`, `reverse_bids` and `race_auction` have no effect.
Global feasibility and dual checks certify the resulting plan. Physical
distances use the original coordinates throughout: the clouds are not
independently centered. Atoms without capacity are left out of the solve,
and their potentials completed afterwards.
Unit prices follow the [matrix solver's numeric range](dense-costs.md#numeric-range-of-unit-costs).
PyTorch supports position, capacity and transported-mass gradients; higher
position derivatives hold the shipments fixed.

### A cost of your own

`cost=` takes a formula of the two points, compiled once and cached. The same path serves the
squared Euclidean cost above `deblais.max_dim` dimensions, without the argument.

::: deblais.symbols

The compiled kernel receives the original coordinates as float64 and prices in double
precision over the full support. W₂ centering, float32 filtering and bounding-box pruning
belong to the precompiled `solve` path. The compiled path uses the network simplex arc pool and
parallel row pricing. [Generate and cache a cost from a formula](symbolic-costs.md)

### Grids, tables of costs, distances

::: deblais.solve_grid

::: deblais.solve_matrix

[Dense GPU example](dense-costs.md) · [Three allowed routes in SciPy CSR](sparse-costs.md)

::: deblais.wasserstein2

## Unbalanced transport

The plan chooses its marginals, and pays a penalty for what they differ from the masses.
The masses are not normalized. [Unbalanced transport](unbalanced-transport.md) has the
objective of each penalty, what its weight means and worked examples.

::: deblais.unbalanced.solve

::: deblais.unbalanced.solve_grid

::: deblais.unbalanced.solve_matrix

### Penalties

::: deblais.TV

::: deblais.KL

::: deblais.L2

::: deblais.Fixed

::: deblais.Divergence

::: deblais.penalty_symbols

## Options

::: deblais.Options

## The result

::: deblais.Plan

## Automatic mode, tuning and runtime

::: deblais.recipe

::: deblais.tune

::: deblais.unbalanced.tune

::: deblais.Tuning

::: deblais.clear_jit_cache

::: deblais.openmp_info

## Constants

- `deblais.__version__`: version of the package.
- `deblais.max_dim`: largest dimension of the points the compiled module
  accepts through `solve` (8 in the wheels; `DEBLAIS_PYTHON_MAX_DIM` when building from
  source).

## Coming from version 1

Version 2 separates what the problem is from how it is solved. A call written for version 1
raises a `TypeError` that gives the new spelling.

| Version 1 | Version 2 |
|---|---|
| `solve(x, y, a, b, m=0.5)` | `solve(x, y, a, b, mass=0.5)` |
| `solve(x, y, a, b, unbalanced=0.1)` | `unbalanced.solve(x, y, a, b, TV(0.1))` |
| `solve(..., threads=8, method="simplex")` | `solve(..., options=Options(threads=8, method="simplex"))` |
| `solve_jit(x, y, cost=c)` | `solve(x, y, cost=c)` |
| `tune(x, y)["options"]` | `tune(x, y).options` |
| `recipe(2, n, n)["method"]` | `recipe(2, n, n).method` |

`solve_grid`, `solve_matrix`, `wasserstein2` and `tune` follow the same rules.
