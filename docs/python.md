# Python API reference

Generated from the docstrings of the package. For explanations and examples,
start with [Getting started](getting-started.md) and [Concepts](concepts.md).

## The interface at a glance

| Problem | Call |
|---|---|
| Balanced transport: the two sides have the same mass | `deblais.solve(x, y, a, b)` |
| [Partial transport](partial-transport.md): a prescribed mass | `deblais.solve(x, y, a, b, mass=amount)` |
| [Unbalanced transport](unbalanced-transport.md): the mass created or destroyed pays a penalty | `deblais.unbalanced.solve(x, y, a, b, penalty)` |

Each of the three exists between point clouds (`solve`), between grids (`solve_grid`) and on a
matrix of costs (`solve_matrix`). The penalty of an unbalanced solve is an object:
`deblais.TV(weight)`, `deblais.KL(weight)`, `deblais.L2(weight)`, a divergence of your own
`deblais.Divergence(function, weight)`, or `deblais.Fixed()` for a side that keeps its masses.
One penalty applies to both sides; with two, the first applies to the sources and the second
to the targets:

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
values. A NumPy record with a single scalar field, even nested, is read as that field;
from a record with several fields, pass one explicitly, such as `samples["height"]`.
Complex, datetime and timedelta arrays must first be converted to the real quantity you
mean. Numerical options, such as the cost exponent, the mass tolerance and the thread
count, also take real scalars.

## Balanced and partial transport

The [cost and dimension table](getting-started.md#choosing-a-cost) lists
the precompiled Euclidean powers, the compiled costs of your own and the matrix interface.

::: deblais.solve

In [partial transport](partial-transport.md), the masses are capacities and are not
normalized: `mass=b.sum()` fills every target when `b.sum() <= a.sum()`, and leaves the
surplus source mass in place. `solve_grid`, `solve_matrix`, `wasserstein2` and `tune` take
the same argument, and `recipe(..., partial=True)` predicts the partial method.

Every method solves partial transport, without a dense cost matrix or a JIT compiler. The
automatic mode follows the rules of [Automatic mode](automatic-mode.md):
`multiscale` on the line or below 4000 points, `decomposition` above. On the line, arcs are priced
along the sorted points (Monge property) for convex costs; `multiscale` clusters the real
points and keeps the reservoirs separate; `decomposition` optimizes source capacities and
target shares in spatial cells, unused capacity included. A partial plan chooses its atoms,
so the auctions do not apply: the options `auction`, `reverse_bids` and `race_auction` have
no effect. Global feasibility and dual checks certify the plan. Distances use the original
coordinates: the clouds are not centered independently. Atoms without capacity are left out
of the solve, and their potentials completed afterwards. Unit prices must fit the
[numeric range of the matrix solver](dense-costs.md#numeric-range-of-unit-costs). PyTorch
gives the gradients with respect to the positions, the capacities and the transported mass;
higher derivatives in the positions hold the shipments fixed.

### A cost of your own

`cost=` takes a formula of the two points, compiled once and cached. The same path serves the
squared Euclidean cost above `deblais.max_dim` dimensions, without `cost=`.

::: deblais.symbols

The compiled kernel receives the original coordinates as float64 and prices in double
precision over the full support. W₂ centering, float32 filtering and bounding-box pruning
belong to the precompiled `solve` path only; the compiled path uses the arc pool of the
network simplex and parallel row pricing. See
[Generate and cache a cost from a formula](symbolic-costs.md).

### Grids, tables of costs, distances

::: deblais.solve_grid

::: deblais.solve_matrix

[Dense GPU example](dense-costs.md) · [Three allowed routes in SciPy CSR](sparse-costs.md)

::: deblais.wasserstein2

## Unbalanced transport

The plan chooses its marginals, and the mass created or destroyed (their difference from
the masses) pays a penalty. The masses are not normalized.
[Unbalanced transport](unbalanced-transport.md) gives the objective of each penalty, the
meaning of its weight, and worked examples.

::: deblais.unbalanced.solve

::: deblais.unbalanced.solve_grid

::: deblais.unbalanced.solve_matrix

### Penalties

::: deblais.TV

::: deblais.KL

::: deblais.L2

::: deblais.Fixed

::: deblais.Divergence

::: deblais.KLMixture

::: deblais.ExpSumDivergence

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

::: deblais.analyze_cost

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
