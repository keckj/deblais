# Python API reference

For explanations and examples,
start with [Getting started](getting-started.md) and [Concepts](concepts.md).
Symbolic costs and divergences, compiled kernels and PyTorch gradients belong to the
Python layer and have no direct C++ counterpart: see [Python vs C++](python-vs-cpp.md).

## The interface at a glance

| Problem | Call |
|---|---|
| Balanced transport: the two sides have the same mass | `deblais.solve(x, y, a, b)` |
| [Partial transport](partial-transport.md): a prescribed mass | `deblais.solve(x, y, a, b, mass=amount)` |
| [Unbalanced transport](unbalanced-transport.md): the mass created or destroyed pays a penalty | `deblais.unbalanced.solve(x, y, a, b, penalty)` |

Each of the three exists between point clouds (`solve`), between grids (`solve_grid`) and on a
matrix of costs (`solve_matrix`). Sparse costs allow only total variation,
optionally with one fixed side. An unbalanced solve takes a [penalty](#penalties)
after the masses. Give one for both sides, or two in source, target order.
The keyword names are `penalty` and `penalty_target`.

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
plan = deblais.solve(x, y, a, b, options=deblais.Options(threads=8, flows="real"))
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
With a partial matrix or callable cost, the [unit cost bound](dense-costs.md#numeric-range-of-unit-costs)
includes two extra points for the reservoirs.

Every precompiled geometric method solves partial transport without a dense cost matrix. The
automatic mode follows the rules of [Automatic mode](automatic-mode.md):
`multiscale` on the line or below 4,000 active points on the larger side, `decomposition` otherwise. On the line, arcs are priced
along the sorted points (Monge property) for convex costs; `multiscale` clusters the real
points and keeps the reservoirs separate; `decomposition` optimizes source capacities and
target shares in spatial cells, unused capacity included. A partial plan chooses its atoms,
so the solver skips assignment auctions and the race between two starts. Global feasibility and dual checks certify the plan. Distances use the original
coordinates: the clouds are not centered independently. Atoms without capacity are left out
of the solve, and their potentials completed afterwards. Unit prices must fit the
[numeric range of the matrix solver](dense-costs.md#numeric-range-of-unit-costs). PyTorch
gives the gradients with respect to the positions, the capacities and the transported mass;
higher derivatives in the positions hold the shipments fixed.

### A cost of your own

`cost=` takes a formula of the two points, compiled once and cached. The same path serves the
squared Euclidean cost above `deblais.max_dim` dimensions, without `cost=`.

::: deblais.symbols
    options:
      show_docstring_description: false

`u, v = deblais.symbols(dim)` returns two NumPy arrays of shape `(dim,)`
containing real [Symox](https://pypi.org/project/symox/) symbols. Give a
scalar expression such as `cost=((u - v)**2).sum()` to `deblais.solve`.
`backend` accepts `None` or `"symox"`.

The compiled kernel receives the original coordinates as float64 and prices in double
precision. A formula that grows with the coordinate gaps can skip whole
boxes of targets. This includes the default squared distance above
`deblais.max_dim`. Other formulas and C++ lambda strings price every
pair at each full pass. See [compiled costs](symbolic-costs.md) for the
dimension limits, starts and gradients.

### Grids, tables of costs, distances

::: deblais.solve_grid

::: deblais.solve_matrix

[Dense GPU example](dense-costs.md) - [Three allowed routes in SciPy CSR](sparse-costs.md)

::: deblais.wasserstein2

With `mass=`, the result is the cost of the partial plan for squared
distances. In the gradient above, replace \(a_i\) by the mass shipped
from \(i\). A source that ships nothing has zero position gradient.

## Unbalanced transport

The plan chooses its marginals, and the mass created or destroyed (their difference from
the masses) pays a penalty. The masses are not normalized.
[Unbalanced transport](unbalanced-transport.md) gives the objective of each penalty, the
meaning of its weight, and worked examples.

::: deblais.unbalanced.solve
    options:
      show_docstring_description: false
      show_docstring_parameters: false
      show_docstring_returns: false

`x`, `y`, `a`, `b`, `p`, `cost`, `cost_grad` and `options` have the same
meaning as in `deblais.solve`. Unit costs must be nonnegative. Supply a
penalty even when you omit the masses, for example
`deblais.unbalanced.solve(x, y, penalty=deblais.KL(0.1))`.
The returned `Plan` holds the chosen `transported_mass` and its `cost`
includes both penalties.

```python
penalty = deblais.KLMixture(0.1, shares=(0.9, 0.1), rates=(1, 10))
first = deblais.unbalanced.solve(x, y, a, b, penalty)
plan = deblais.unbalanced.solve(x, y, a, b, penalty, deblais.Fixed(), start=first)
```

`start` supplies the arc indices of a previous `Plan` for a nearby problem.
The [forest simplex](unbalanced-transport.md#source-and-target) accepts
it for clouds, grids and dense matrices. Total variation alone or with
`Fixed` uses the network simplex and refuses it. With a compiled cost,
a nonempty start needs a [monotone formula](symbolic-costs.md#evaluation-and-cache).
The forest simplex uses real flows and requires `method="auto"`.
See [PyTorch gradients](unbalanced-transport.md#gradients-of-a-divergence)
for derivatives in the masses and weights.

::: deblais.unbalanced.solve_grid
    options:
      show_docstring_description: false

As in `deblais.solve_grid`, the arcs and potentials index cells by their
row-major flat index. Empty cells can take part under `L2`, on the cheaper
side under unequal `TV` weights, or when a custom function permits it.

```python
plan = deblais.unbalanced.solve_grid(image_a, image_b, deblais.KL(0.1))
```

::: deblais.unbalanced.solve_matrix
    options:
      show_docstring_description: false

Costs must be nonnegative. A [dense matrix](dense-costs.md) takes
every penalty below. The forest simplex reads every pair and uses
real flows. A [sparse matrix](sparse-costs.md) takes `TV` with an
optional `Fixed` side. Each positive mass on that side needs a stored
route. Only the dense forest simplex takes a start.

```python
plan = deblais.unbalanced.solve_matrix(C, a, b, deblais.KL(5.0))
```

### Penalties

Give each side a nonnegative weight or fix its masses with `deblais.Fixed()`.
With both sides fixed, use `deblais.solve`. A zero weight frees the side of
charge. Formulas that divide by the weight assume it is positive.

| Constructor | What the penalty specifies |
| --- | --- |
| `deblais.TV(weight)` | Price per unit created or destroyed |
| `deblais.KL(weight)` | Kullback-Leibler divergence |
| `deblais.L2(weight)` | Half the squared difference |
| `deblais.Fixed()` | The marginal must equal the supplied masses |
| `deblais.KLMixture(weight, shares=(1.0,), rates=(1.0,), shift=0.0)` | A mixture with a possible shift |
| `deblais.ExpSumDivergence(law, weight=1.0, *, offset=None)` | Marginal as a function of price |
| `deblais.Divergence(function, weight=1.0, *, grad=None, hess=None, grad_a=None)` | Penalty as a function of marginal and mass |

::: deblais.TV
    options:
      show_docstring_description: false

A side pays \(\lambda \sum_i \lvert r_i - a_i \rvert\). With the same
price on both sides, a shipment can cost at most \(2\lambda\) per unit.
With different prices, the cheaper side can create mass. See the
[solver table](unbalanced-transport.md#source-and-target) for mixed pairs.

::: deblais.KL

::: deblais.L2

::: deblais.Fixed

::: deblais.KLMixture
    options:
      show_docstring_description: false

For a point of mass \(a > 0\) at price \(q\) (potential divided by
weight), the normalized shares \(w_k\), rates \(c_k\) and shift \(\delta\)
give the marginal

$$
r(q) = \max\left((a + \delta) \sum_k w_k e^{-c_k q} - \delta, 0\right).
$$

Equal rates are merged. One rate \(c\) gives
\(\mathrm{KL}(r + \delta \mid a + \delta) / c\).

::: deblais.ExpSumDivergence
    options:
      show_docstring_description: false

`law` and `offset` are dictionaries from a rate to coefficients in
increasing degree, with at most eight distinct rates in all and degree
at most ten. They give \(S\) and \(F\), respectively. The default offset
is zero. For positive reference masses, the marginal decreases with the
price until it reaches zero.

$$
r(q) = a S(q) + F(q), \qquad
S(q) = \sum_j P_j(q)e^{\mu_j q}, \quad F(q) = \sum_j Q_j(q)e^{\mu_j q}.
$$

With \(S(0) = 1\) and \(F(0) = 0\), the point holds its mass at price
zero. At the price \(q\) where it holds \(r\), the divergence is

$$
D(r \mid a) = \int_0^q \bigl(r(t) - r\bigr)\,dt .
$$

Neither law class needs a compiler for the penalty. Both skip points
without mass and support PyTorch gradients in positive masses and weights.
See [examples of laws](unbalanced-transport.md#a-divergence-given-by-its-law).

::: deblais.Divergence
    options:
      show_docstring_description: false

Give a convex function of \(r\) whose slope eventually becomes positive.
The solver uses successive tangent quadratic problems. A point without
mass can participate if \(D(1 \mid 0)\) is finite. Mass gradients on
that side require positive reference masses.

- A Symox expression supplies its derivatives by symbolic differentiation.
- A C++17 lambda string takes two floats `r, a` and requires `grad` in the
  same form. The second derivative `hess` is optional.
  For PyTorch mass gradients, also supply `grad_a`, the derivative in `a`.

Expressions and lambda strings need Linux and a C++17 compiler. See [a penalty of your own](unbalanced-transport.md#a-penalty-of-your-own).

::: deblais.penalty_symbols
    options:
      show_docstring_description: false

Returns two Symox symbols for the marginal and the reference mass.
`backend` accepts `None` or `"symox"`.

```python
import symox

r, a = deblais.penalty_symbols()
hellinger = deblais.Divergence(2 * (symox.sqrt(r) - symox.sqrt(a))**2, 0.1)
```

## Options

::: deblais.Options
    options:
      show_docstring_parameters: false
      show_docstring_description: false

Pass `options=deblais.Options(...)`, a dictionary of fields or a `Tuning`.
`options.replace(threads=4)` returns a new settings object. The first four
fields below also apply to matrices and compiled costs. Leave the others
at their defaults for these inputs.

| Field | Default | Meaning |
| --- | --- | --- |
| `threads` | `0` | OpenMP default |
| `flows` | `"auto"` | Choose eligible integer flows or real flows. Force `"integer"` or `"real"` |
| `potentials` | `True` | Return dual potentials, needed for mass gradients and certification |
| `mass_tolerance` | `1e-6` | Maximum relative difference of balanced totals |
| `method` | `"auto"` | `"line"`, `"simplex"`, `"multiscale"` or `"decomposition"` where applicable |
| `sweeps` | `-1` | Automatic, two per decomposition level. Zero selects multiscale without sweeps |
| `cell` | `0` | Automatic, 384 sources below 300,000 points on the larger side and 512 otherwise |
| `auction` | `True` | Use auctions for balanced assignments |
| `reverse_bids` | `False` | Alternate forward and reverse auction bids |
| `pool` | `0` | Automatic arc pool size per source |
| `helpers` | `-1` | Automatic number of pricing helpers |
| `min_size` | `0` | Automatic coarsest level size |
| `orientation` | `"auto"` | Force `"as_given"` or `"swapped"` to fix the direction of the solve |
| `race_auction` | `False` | Split the threads between assignment solves with and without auctions |

See [Automatic mode](automatic-mode.md) for the thresholds and
[unbalanced transport](unbalanced-transport.md#inputs-and-arithmetic)
for the restrictions by penalty.

## The result

| `Plan` field | Meaning |
| --- | --- |
| `source`, `target`, `mass` | Arc endpoints (int64) and shipments, sorted by source then target. `len(plan)` counts arcs |
| `shape` | Source and target counts, `(n, m)` |
| `cost` | Transport cost plus any marginal penalties |
| `potential_source`, `potential_target` | Dual potentials `f` and `g`, or `None` if disabled |
| `transported_mass` | Amount specified in partial transport or chosen in unbalanced transport, otherwise `None` |
| `potential_mass` | Multiplier of the prescribed amount for partial plans with potentials, otherwise `None` |
| `p` | Geometric exponent, or `None` for a matrix or custom cost |
| `status` | `"optimal"` or `"stalled"` when optimality could not be confirmed |
| `method` | `"line"`, `"simplex"`, `"multiscale"` or `"decomposition"` |
| `stats` | Dictionary of timings, counters and solver choices |

`stats` has the [C++ counters](cpp.md#plan), including `seconds_start`,
`local_problems` and `penalty_law`. The last is true when the simplex
obtained the plan directly from the laws. For balanced, partial and
unbalanced potentials see [Concepts](concepts.md#the-potentials),
[the price of mass](partial-transport.md#potentials-and-the-price-of-mass)
and [unbalanced transport](unbalanced-transport.md).

`plan.map()` averages the destinations of the mass actually shipped
by each source. A source that ships nothing has a row of NaNs, even
if its original mass was positive. A matrix plan needs `plan.map(y)`
with explicit target values.

::: deblais.Plan
    options:
      show_docstring_attributes: false

## Certificates

The independent checks below are in the development version. They take
point clouds of dimension 1 through `deblais.max_dim` with the geometric
cost \(\lvert x-y\rvert^p\). Repeat the masses and exponent of the solve
and keep its finite potentials. For a grid, pass the cell coordinates
and flattened masses in row-major order. Neither function takes a cost
matrix or a custom cost.

::: deblais.certify
    options:
      show_docstring_description: false

Omit `mass` for a balanced plan. For a partial plan, supply the prescribed
amount. The check uses the capacities and the multiplier `plan.potential_mass`.

```python
plan = deblais.solve(x, y, a, b, mass=0.5)
check = deblais.certify(plan, x, y, a, b, mass=0.5)
print(check.gap, check.optimal())
```

::: deblais.unbalanced.certify
    options:
      show_docstring_description: false

Give the same penalties in the same order, including a fixed side.

```python
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.5), deblais.Fixed())
check = deblais.unbalanced.certify(plan, x, y, a, b, deblais.KL(0.5), deblais.Fixed())
```

::: deblais.Certificate
    options:
      show_docstring_attributes: false
      show_docstring_description: false

Both calls return a `deblais.Certificate`. `optimal(tol=1e-9)` requires
a full pair check, finite objectives, and `strict_gap`, both marginal
errors and `strict_cost_error` at most `tol`. With `all_pairs=False`, `dual_violation` is
NaN and `optimal()` is false. Use double precision inputs when checking
small tolerances, since PyTorch can round the returned plan.

| Field | Meaning |
| --- | --- |
| `primal`, `dual` | Recomputed objective and dual value |
| `gap` | Relative gap, absolute when the primal is zero |
| `transport_gap`, `source_gap`, `target_gap` | Contributions from arcs and each side. The partial amount term goes with the sources |
| `marginal_error`, `local_marginal_error` | Violations of hard constraints relative to the side total and to each point's mass, respectively |
| `dual_violation` | Largest pair violation relative to the largest cost |
| `cost_error` | Discrepancy between `plan.cost` and `primal` past the rounding of the plan, relative to a positive primal |
| `strict_gap` | Gap with no rounding allowance plus `repair_cost`: the value `optimal()` compares with `tol` |
| `repair_cost` | Upper bound on the cost of restoring the hard constraints, infinite when a violation cannot be priced |
| `strict_cost_error` | `cost_error` with no rounding allowance |
| `conditional` | The check relied on the values and slopes of a divergence function |

For balanced plans, `dual` uses the supplied potentials and `gap` takes
the larger of the original gap and the bound after repairs. It is all
in `transport_gap`. For partial and unbalanced plans the full check
repairs the potentials. `gap` discounts roundoff and serves as a
diagnostic; `strict_gap` does not and decides. `TV`, `KL`, `L2` and
unshifted KL mixtures have closed forms. Shifted mixtures and other
custom functions use the conditional check. See the [C++ reference](cpp.md#certificates).

## Automatic mode, tuning and runtime

::: deblais.recipe
    options:
      show_docstring_description: false
      show_docstring_parameters: false

Returns the `Options` predicted from the dimension, sizes and exponent.
Use `partial=True` or `unbalanced=True` for partial transport or total
variation. The prediction cannot see the point distribution or the
zero masses. Other penalties use the forest simplex.

::: deblais.tune
    options:
      show_docstring_description: false

Time several configurations for these point clouds. The returned
`Tuning` holds the selected settings, their time and the plan. Reuse
`tuned.options` for similar problems. See [tuning for your clouds](automatic-mode.md#tuning-for-your-clouds)
for the search order and stopping rules.

```python
tuned = deblais.tune(x, y)
for x, y in batches:
    loss = deblais.wasserstein2(x, y, options=tuned.options)
```

::: deblais.unbalanced.tune
    options:
      show_docstring_description: false

With one kind of penalty on the unfixed sides, `TV` searches settings
and `KL` or `L2` times the single available method. Mixed kinds, laws
and user functions are refused.

::: deblais.Tuning

::: deblais.analyze_cost
    options:
      show_docstring_description: false

`print(deblais.analyze_cost(cost, dim))` reports whether the solver
can prove that a [symbolic cost](symbolic-costs.md#evaluation-and-cache)
grows with the absolute coordinate gaps. If the proof fails, the
report points to the part of the formula where it stopped. A C++
lambda string cannot be analyzed.

::: deblais.clear_jit_cache

::: deblais.openmp_info

## Constants

- `deblais.__version__`: version of the package.
- `deblais.max_dim` is the largest precompiled geometric dimension
  (8 in the wheels, set by `DEBLAIS_PYTHON_MAX_DIM` at build time).
  Above it `solve` can compile the squared distance or a custom cost.

## Coming from version 1

Version 2 separates what the problem is from how it is solved. The version 1 keywords below
raise a `TypeError` with the new spelling. Tuning and recipe results now
use attributes.

| Version 1 | Version 2 |
|---|---|
| `solve(x, y, a, b, m=0.5)` | `solve(x, y, a, b, mass=0.5)` |
| `solve(x, y, a, b, unbalanced=0.1)` | `unbalanced.solve(x, y, a, b, TV(0.1))` |
| `solve(..., threads=8, method="simplex")` | `solve(..., options=Options(threads=8, method="simplex"))` |
| `solve_jit(x, y, cost=c)` | `solve(x, y, cost=c)` |
| `tune(x, y)["options"]` | `tune(x, y).options` |
| `recipe(2, n, n)["method"]` | `recipe(2, n, n).method` |

`solve_grid`, `solve_matrix`, `wasserstein2` and `tune` follow the same rules.
