# Unbalanced transport

[Partial transport](partial-transport.md) moves a prescribed amount of mass.
Unbalanced transport is given a price instead: every unit of mass that a
source keeps, and every unit that a target does not receive, pays a penalty
\(\lambda\). The solver chooses how much mass moves, and which.

\[
\min_{P \ge 0} \; \sum_{i,j} P_{ij} \, C_{ij}
\; + \; \lambda \sum_i \Bigl| \sum_j P_{ij} - a_i \Bigr|
\; + \; \lambda \sum_j \Bigl| \sum_i P_{ij} - b_j \Bigr| .
\]

The two penalties are the total variations between the marginals of the plan
and the masses \(a\) and \(b\). The masses are not normalized, and their
totals need not agree.

A shipped unit saves the penalty twice, once on each side. So a unit moves
while it costs less than \(2\lambda\), and no shipment of the plan costs
more: \(2\lambda\) is a threshold on the costs, in the unit of the costs.

The result is exact, as for balanced and partial transport: an optimal
vertex with its dual certificate, without regularization.

## Three penalties

What the mass off the plan pays can be counted in three ways, and each
gives another answer to "how much moves". Below, a source of mass \(a_i\)
sends \(r_i\), and \(f_i\) is its potential. `unbalanced_type` names the
penalty, and `unbalanced` is its \(\lambda\), a price in the unit of the
costs in all three.

| Penalty | `unbalanced_type` | The source pays | It sends | Solved for |
| --- | --- | --- | --- | --- |
| **Total variation** | `"TV"`, the default | \(\lambda \, \lvert r_i - a_i \rvert\) | a unit moves or stays | point clouds, grids, cost matrices, compiled costs |
| **Kullback-Leibler** | `"KL"` | \(\lambda \bigl( r_i \log \tfrac{r_i}{a_i} - r_i + a_i \bigr)\) | \(r_i = a_i \, e^{-f_i / \lambda}\) | point clouds and grids |
| **Quadratic** | `"L2"` | \(\tfrac{\lambda}{2} \, (r_i - a_i)^2\) | \(r_i = \max(a_i - f_i / \lambda, \, 0)\) | point clouds and grids |

- **Total variation.** Every unit that stays pays the same price, so a
  unit moves or stays: \(2\lambda\) is a threshold on the costs. Examples:
  [cut and fill](cut-and-fill.md),
  [tracking particles](particle-tracking.md) and
  [dispatching rides](ride-dispatch.md).
- **Kullback-Leibler.** Each mass is multiplied by a factor and never
  vanishes: a growth or a decay. Example:
  [the growth of a population](population-growth.md).
- **Quadratic.** Each mass moves in proportion to its price and can reach
  zero: a supply or a demand curve. Example:
  [prices between farms and towns](grain-markets.md).

All three are solved exactly, with a dual certificate and without
regularization. This page follows the total variation first; the
[two other penalties](#kullback-leibler-and-quadratic-penalties) have
their section below.

## A first plan

Pass `unbalanced` to `solve`. The fourth source is far from every target:

```python
import numpy as np
import deblais

x = np.array([0., 1., 2., 10.])
y = np.array([0.1, 1.3, 2.6])
a, b = np.ones(4), np.ones(3)

plan = deblais.solve(x, y, a, b, unbalanced=0.1)
plan.dense()
# [[1., 0., 0.],
#  [0., 1., 0.],
#  [0., 0., 0.],
#  [0., 0., 0.]]
plan.transported_mass  # 2.0
plan.cost              # 0.4 = 0.01 + 0.09 + 0.1 * (2 + 1)
```

The three closest pairs cost 0.01, 0.09 and 0.36. With \(\lambda = 0.1\) a
pair is worth shipping below 0.2: two pairs move, two units stay on the
sources and one unit is missing on the targets. A larger penalty ships the
third pair too, and no penalty moves the outlier, since it has no target
left:

```python
deblais.solve(x, y, a, b, unbalanced=0.2).transported_mass   # 3.0
deblais.solve(x, y, a, b, unbalanced=100.).transported_mass  # 3.0
deblais.solve(x, y, a, b, unbalanced=0.004).transported_mass # 0.0
```

The same option selects unbalanced transport everywhere:

| Call | Costs |
| --- | --- |
| `solve(x, y, a, b, unbalanced=...)`, `wasserstein2`, `tune` | \(\lvert x - y \rvert^p\) between two point clouds |
| `solve_grid(a, b, unbalanced=...)` | the same between two grids of masses |
| `solve_matrix(C, a, b, unbalanced=...)` | a dense or sparse matrix of nonnegative prices |
| `solve_jit(cost, x, y, a, b, unbalanced=...)` | a compiled formula with nonnegative values |
| `Options::unbalanced`, `MatrixOptions::unbalanced` | the [C++ interface](cpp.md) |

`unbalanced_type="TV"` names the penalty, and is the default.
`solve`, `solve_grid` and `tune` take `"KL"` and `"L2"` as well, the
[Kullback-Leibler and quadratic penalties](#kullback-leibler-and-quadratic-penalties);
in C++, `Options::penalty`.

## The penalty

- The penalty is finite and nonnegative, in the unit of the costs.
  `unbalanced=0` ships nothing that has a positive cost.
- The costs must be nonnegative: a negative price would pay for shipping
  more than the masses, which is another problem. Such a cost raises a
  `ValueError`.
- `unbalanced` excludes `m`: the amount is a result here.
- A pair `(sources, targets)` gives each side its own penalty, and
  `math.inf` fixes a side: see [a penalty for each side](#a-penalty-for-each-side).
- Omitted masses are uniform probabilities, of total one on each side.
  `mass_tolerance` belongs to the balanced problem and has no effect.
- `flows="integer"` needs integer masses. `flows="auto"` uses integer flows
  for such inputs and real flows otherwise.
- With a large penalty the plan ships all it can, \(\min(\sum_i a_i,
  \sum_j b_j)\): this is the partial plan of that amount, and the balanced
  plan when the totals agree. Past the largest cost, the penalty only adds
  \(\lambda \, \lvert \sum_i a_i - \sum_j b_j \rvert\) to the cost.

## What the plan holds

`plan.cost` is the whole objective, penalties included, and
`plan.transported_mass` the amount \(m\) that moved. Since no atom ships or
receives more than its mass, the two parts of the cost are

```python
left = a.sum() + b.sum() - 2 * plan.transported_mass  # mass that stays, both sides
penalties = penalty * left
transport = plan.cost - penalties                     # sum of P_ij C_ij
```

The plan holds the shipments only, as for partial transport: the mass that
each source keeps is `a - np.bincount(plan.source, plan.mass, minlength=len(a))`.

## Potentials

The dual problem bounds the potentials by the penalty:

\[
\max_{f,\, g} \; \sum_i a_i f_i + \sum_j b_j g_j
\quad \text{subject to} \quad
f_i + g_j \le C_{ij}, \qquad \lvert f_i \rvert \le \lambda, \qquad \lvert g_j \rvert \le \lambda .
\]

The plan returns them as `plan.f` and `plan.g`. At the optimum the two
objectives are equal, and the potentials are the derivatives of the optimal
cost with respect to the masses:

- a source that keeps a part of its mass has \(f_i = \lambda\): one more
  unit there would stay too, and pay the penalty;
- a source that ships all of its mass has \(f_i \le \lambda\). A negative
  value means that more mass there would lower the cost, by serving a target
  that pays the penalty or by replacing a longer shipment;
- a pair that ships mass satisfies \(C_{ij} = f_i + g_j \le 2\lambda\).

```python
plan = deblais.solve(x, y, a, b, unbalanced=0.1)
plan.f  # [0.1, 0.1, 0.1, 0.1]
plan.g  # [-0.09, -0.01, 0.1]
```

Where the optimal cost has a corner, as with these unit masses, the
potentials are subgradients and several choices are valid.
`plan.potential_mass` is `None`: the price of mass is given, \(2\lambda\).
With `potentials=False` the potentials are `None` too.

## A penalty for each side

`unbalanced` also takes a pair: the penalty \(\lambda_s\) of the sources,
then the penalty \(\lambda_t\) of the targets.

\[
\min_{P \ge 0} \; \sum_{i,j} P_{ij} \, C_{ij}
\; + \; \lambda_s \sum_i \Bigl| \sum_j P_{ij} - a_i \Bigr|
\; + \; \lambda_t \sum_j \Bigl| \sum_i P_{ij} - b_j \Bigr| .
\]

A shipped unit saves one penalty on each side, so a unit moves while it
costs less than \(\lambda_s + \lambda_t\). The two prices also open a
second way to serve the side that pays more. Say the targets do,
\(\lambda_t > \lambda_s\): a unit that a target lacks costs \(\lambda_t\),
or the cost to its nearest source plus \(\lambda_s\) once that source ships
a unit more than its mass. So:

- the side that pays more never holds more than its masses;
- the side that pays less may: a target closer than
  \(\lambda_t - \lambda_s\) to a source is served in full, with mass that
  the source does not have;
- `math.inf` fixes a side. Its marginal is then its masses, as in balanced
  transport, and the other side gains or loses what it takes, at its
  price. One penalty at least must be finite.

```python
b = np.array([1., 1., 2.])  # the third target asks for two units

plan = deblais.solve(x, y, a, b, unbalanced=(0.1, 0.5))
plan.dense()
# [[1., 0., 0.],
#  [0., 1., 0.],
#  [0., 0., 2.],
#  [0., 0., 0.]]
plan.cost  # 1.02 = 0.01 + 0.09 + 2 * 0.36, and 0.1 for each of two units
plan.f     # [0.1, 0.1, -0.1, 0.1]
plan.g     # [-0.09, -0.01, 0.46]
```

The source at 2 ships two units with a mass of one: the second unit pays
its penalty, 0.1, as the unit of the outlier does for staying. With
`unbalanced=0.1` alone, the third pair costs 0.36, more than
\(2\lambda\), and nothing reaches that target. With
`unbalanced=(0.1, math.inf)` the targets are fixed, and the plan here is
the same: every target is served, whatever it costs.

- **What the plan holds.** `plan.transported_mass` is the mass of the
  plan, the units created included. The two penalties are read on the
  marginals: `abs(plan.dense().sum(1) - a).sum()` is what the sources pay
  for, and `abs(plan.dense().sum(0) - b).sum()` what the targets pay for.
- **Potentials.** Each side has its bound: \(\lvert f_i \rvert \le
  \lambda_s\) and \(\lvert g_j \rvert \le \lambda_t\). A point that keeps
  mass has the penalty of its side as potential, and a point that holds
  more than its mass the opposite, \(f_i = -\lambda_s\) above.
- **Gradients.** With PyTorch, the derivative of the cost with respect to
  each penalty is the total variation of its side. A fixed side has none.
- **Points without mass.** A point of the cheaper side is a place where
  mass can appear, whatever its mass: an empty source close to a target
  serves it. Leave such points out of the cloud when they must not.
- **Same support.** Between two measures on the same points, two images on
  one grid for instance, every missing unit can appear where it is missed,
  at the smaller price. The plan is then the one of the smaller penalty
  alone, completed in place: two prices matter between different supports.
- **Where it applies.** Point clouds, grids, cost matrices and compiled
  costs, with every method and with integer flows. With sparse costs, a
  fixed side needs a stored route to each of its masses.

The problem is solved exactly, by the same solver. When the targets pay
more, a target at cost \(d_j\) of its nearest source can lower each of its
costs by \(\delta_j = \min(d_j, \, \lambda_t - \lambda_s)\): what remains is
the problem of the penalty \(\lambda_s\) alone, whose plan is completed by
the units that the nearest sources create. The potentials are shifted
back, and the certificate is checked on the costs as given.

## Unbalanced or partial

Both problems choose the mass that moves, and their plans are the same
family: the unbalanced plan of penalty \(\lambda\) is a partial plan of
amount `plan.transported_mass`, and a partial plan of multiplier
\(h\) = `plan.potential_mass` is optimal for the penalty \(h / 2\).
`unbalanced=penalty` has the meaning it has in `ot.solve` of POT with
`unbalanced_type="TV"`, and the plan is the one of
`ot.partial.partial_wasserstein_lagrange` with `reg_m = 2 * penalty`.

A [penalty for each side](#a-penalty-for-each-side) has no partial
counterpart: a partial plan never holds more than the masses.

- Use `m` when the amount is known: the number of pairs to match, the bikes
  a crew can move in one night ([example](bike-rebalancing.md)).
- Use `unbalanced` when a price is known: the largest cost of a shipment
  worth making, such as the squared largest displacement of a particle
  between two frames ([example](particle-tracking.md)). One solve replaces the
  [bisection on the amount](partial-transport.md#a-price-instead-of-an-amount).

## Gradients with PyTorch

`plan.cost` is differentiable with respect to the positions, the masses and
the penalty. The gradients of the masses are the potentials, and the
gradient of the penalty is the mass that stays:

```python
import torch

x = torch.tensor([0., 1., 2., 10.], requires_grad=True)
y = torch.tensor([0.1, 1.3, 2.6])
a = torch.ones(4, requires_grad=True)
penalty = torch.tensor(0.1, requires_grad=True)

plan = deblais.solve(x, y, a, torch.ones(3), unbalanced=penalty)
plan.cost.backward()
x.grad        # [-0.2, -0.6, 0., 0.]: 2 (x - y) on the sources that ship
a.grad        # plan.f
penalty.grad  # 3.0 = 4 + 3 - 2 * 2
```

The gradients of the masses need `potentials=True`, the default. With a
dense PyTorch cost, the gradient of `solve_matrix` with respect to the cost
is the plan.

## Methods

The methods of [partial transport](partial-transport.md) apply, and all of
them are exact:

- `"line"`, for points on a line and \(p \ge 1\), prices the arcs along the
  sorted points;
- `"simplex"` solves the whole problem by the network simplex;
- `"multiscale"` starts it from the plan of coarser clouds, and
  `"decomposition"` improves this start cell by cell before the last solve.

The coarse levels and the cells solve unbalanced problems with the same
penalty: the penalties of the atoms add up over the cells, so each cell
chooses its own amount. The last solve, on all the points, certifies the
plan. `method="auto"` follows the rules of partial transport, as
`recipe(dim, n, m, unbalanced=True)` reports: the multiscale start on a line
and below 4000 points, the decomposition above. The cost matrix is never stored, and atoms without
mass are left out of the solve. The auctions do not apply.

| Points (2D, unit masses) | Balanced | Partial, 80 % | Unbalanced, \(\lambda = 0.002\) | Unbalanced, \(\lambda = 0.05\) |
| --- | --- | --- | --- | --- |
| 8000 | 1.4 s | 0.9 s | 1.1 s | 2.0 s |
| 32000 | 3.4 s | 2.6 s | 4.6 s | 8.3 s |

Uniform points in the unit square, the targets shifted by 0.05 on both
axes, 8 threads. The larger penalty ships 98 % of the mass.

## Kullback-Leibler and quadratic penalties

`unbalanced_type="KL"` and `"L2"` replace the total variation of each
marginal by another measure of its distance to the masses given. With
\(r = P \mathbf{1}\) the marginal of the sources and \(s = P^T \mathbf{1}\)
the one of the targets:

\[
\min_{P \ge 0} \; \sum_{i,j} P_{ij} \, C_{ij}
\; + \; \lambda \, D(r \mid a) \; + \; \lambda \, D(s \mid b),
\qquad
D(r \mid a) =
\begin{cases}
\sum_i \bigl( r_i \log \tfrac{r_i}{a_i} - r_i + a_i \bigr) & \text{Kullback-Leibler,} \\[2pt]
\tfrac{1}{2} \sum_i (r_i - a_i)^2 & \text{quadratic.}
\end{cases}
\]

The same four points as [above](#a-first-plan), with the same penalty:

```python
x = np.array([0., 1., 2., 10.])
y = np.array([0.1, 1.3, 2.6])
a, b = np.ones(4), np.ones(3)

plan = deblais.solve(x, y, a, b, unbalanced=0.1, unbalanced_type="KL")
plan.dense().round(4)
# [[0.9512, 0.    , 0.    ],
#  [0.    , 0.6376, 0.    ],
#  [0.    , 0.    , 0.1653],
#  [0.    , 0.    , 0.    ]]
plan.transported_mass  # 1.754
plan.cost              # 0.349, penalties included

plan = deblais.solve(x, y, a, b, unbalanced=0.1, unbalanced_type="L2")
plan.dense().round(4)
# [[0.95, 0.  , 0.  ],
#  [0.  , 0.55, 0.  ],
#  [0.  , 0.  , 0.  ],
#  [0.  , 0.  , 0.  ]]
plan.transported_mass  # 1.5
```

Where the total variation ships a pair or leaves it, these two ship a
part of it, smaller as the pair costs more. Under the Kullback-Leibler
penalty every pair ships some: \(e^{-0.05}\), \(e^{-0.45}\) and
\(e^{-1.8}\) here, and the outlier itself ships \(10^{-237}\). Under the
quadratic penalty the amount falls in a straight line and reaches zero:
the third pair, which costs 0.36, ships nothing.

### What the plan holds

The plan is sparse, as every plan of the library: its arcs form a forest,
at most one arc less than there are points. `plan.cost` includes the two
penalties and `plan.transported_mass` is the amount that moves.

The potentials are the dual solution. They satisfy
\(f_i + g_j \le C_{ij}\), with equality on the arcs, and the marginals
follow them:

| | Kullback-Leibler | Quadratic |
| --- | --- | --- |
| A source sends | \(r_i = a_i \, e^{-f_i / \lambda}\) | \(r_i = \max(a_i - f_i / \lambda, \, 0)\) |
| It sends nothing | never, with a mass | when \(f_i \ge \lambda \, a_i\) |
| Cost, from the potentials | \(\lambda \sum_i a_i \bigl( 1 - e^{-f_i / \lambda} \bigr) + \dots\) | \(\sum_i \bigl( a_i f_i - \tfrac{f_i^2}{2 \lambda} \bigr) + \dots\) |

and the same for the targets with \(g\) and \(b\). A positive potential
means that the point sends less than its mass, a negative one that it
sends more: under both penalties a marginal may exceed the masses given,
which the total variation never does. The masses are not normalized.

- Under the Kullback-Leibler penalty, a point without mass ships nothing,
  whatever the price: such points are left out of the solve, and their
  potential is the largest that the other side leaves them.
- Under the quadratic penalty, a point without mass may still receive or
  send some, and is kept.
- When the penalty grows, the plan tends to the balanced one if the totals
  agree, and its cost to the balanced cost.

### One penalty per side

`unbalanced` also takes a pair, the penalty of the sources then the one
of the targets. `math.inf` fixes a side: its marginal is then its masses,
as in balanced transport, and the other side alone gains or loses mass.

```python
plan = deblais.solve(x, y, a, b, unbalanced=(0.1, np.inf), unbalanced_type="KL")
plan.dense().sum(0)  # [1., 1., 1.]: every target is served
plan.dense().sum(1)  # [1., 1., 1., 0.]
plan.g               # [0.01, 0.09, 0.36]
```

- One penalty at least must be finite. With a fixed side, the totals need
  not agree: the free side follows.
- A penalty of zero makes its side free of charge: each point of the other
  side then deals with its closest point alone, and its potential is the
  cost between them.
- The total variation takes a pair too, with another meaning for the side
  that pays less: [a penalty for each side](#a-penalty-for-each-side).

[The growth of a population](population-growth.md) fixes the targets, and
[the prices between farms and towns](grain-markets.md) give each side its
slope.

### Gradients

`plan.cost` is differentiable with respect to the positions, the masses
and the penalties. The gradient of a mass is what one more unit would
add to the cost, \(\lambda (1 - e^{-f_i/\lambda})\) or
\(\min(f_i, \lambda a_i)\), and \(f_i\) on a fixed side. The gradient of
a penalty is the divergence \(D\) of its side, or of both when one
penalty serves both.

```python
x = torch.tensor([0., 1., 2., 10.], dtype=torch.float64, requires_grad=True)
y = torch.tensor([0.1, 1.3, 2.6], dtype=torch.float64)
a = torch.ones(4, dtype=torch.float64, requires_grad=True)
penalty = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)

plan = deblais.solve(x, y, a, torch.ones(3, dtype=torch.float64), unbalanced=penalty, unbalanced_type="L2")
plan.cost.backward()
x.grad        # [-0.19, -0.33, 0., 0.]
a.grad        # [0.005, 0.045, 0.1, 0.1]
penalty.grad  # 1.705
```

### How it is solved

These two penalties are not linear, and the network simplex of the total
variation does not apply. The solver is a simplex on forests: it keeps a
spanning forest of arcs, on which the potentials and the flows are known
in closed form from one number per tree, and pivots arcs in and out until
no pair violates \(f_i + g_j \le C_{ij}\). On large clouds it starts
from a balanced transport between the marginals that a prediction of the
potentials asks for, and the pivots finish the work. The search for the
violated pairs runs over every pair at the end: the plan returned is
`"optimal"` when none is left, `"stalled"` otherwise. The cost matrix is
never stored.

- `method="auto"` and real flows only: the options of the other methods
  are not used.
- `solve`, `solve_grid`, `tune` and the C++ `solve` accept them. Cost
  matrices and compiled costs take the total variation only.
- Any dimension and any \(p > 0\); the search for the violated pairs is
  fastest for \(p = 2\) in dimension 1 to 3.

### In C++

```cpp
deblais::Options options;
options.penalty = deblais::Penalty::kullback_leibler;  // or Penalty::quadratic
options.unbalanced = 0.1;  // both sides, or the sources alone when the targets have their own:
options.unbalanced_target = std::numeric_limits<double>::infinity();  // here, fixed to their masses
deblais::Plan plan = deblais::solve<2>(source, target, options);
```

## A penalty of your own

!!! warning "Experimental"

    This part of the interface may change in a later version.

`penalty=` takes a divergence \(D(r \mid a)\) of your own in place of
the three of `unbalanced_type`: the plan pays
\(\lambda \sum_i D(r_i \mid a_i)\) on each side, where \(r_i\) is the mass
that a point ships and \(a_i\) the mass it has. The weight \(\lambda\) is
still `unbalanced`, one number or [a pair](#one-penalty-per-side).

```python
r, a = deblais.penalty_symbols()               # Symox symbols
hellinger = 2 * (symox.sqrt(r) - symox.sqrt(a)) ** 2

plan = deblais.solve(x, y, masses_x, masses_y, unbalanced=0.1, penalty=hellinger)
plan.status  # "optimal"
```

The divergence is given in one of three forms:

- an expression of `deblais.penalty_symbols()`, as above: it is
  differentiated symbolically and compiled to native code;
- a C++17 lambda in a string,
  `"[](double r, double a) { return ...; }"`, with its derivative in
  \(r\) as `penalty_grad`;
- a Python function `f(r, a)` with `penalty_grad`, both compiled by Numba.

A pair `penalty=(D_sources, D_targets)` gives each side its divergence. For
every \(a > 0\), \(D\) must be convex in \(r\), with a slope
`penalty_grad` that does not decrease and becomes positive. It need not be
smooth, nor hold every mass:

- it may have linear pieces, as a function of Huber does past a mass: the
  masses of a piece share one price, and the plan chooses among them;
- it may have corners, as the total variation \(|r - a|\) does: give at
  the corner any slope between those of its two sides;
- it may have a ceiling, a mass past which \(D\) has no value, reached
  with a finite slope or with one that goes to infinity, as in the
  [entropy of a range](palette-range.md): no marginal passes it. The
  ceiling may be under the mass \(a\) of the point;
- it may have a floor, a mass above zero under which \(D\) has no value:
  every point of that side then receives at least that much. Return an
  infinite value (`HUGE_VAL`) outside the range.

When the ranges of the two sides hold no total mass in common, a floor of
one side above the ceilings of the other, there is no plan, and `solve`
says so with an error before computing anything. The least
of \(D\) need not be at \(r = a\): the
[queue of a counter](queue-anarchy.md) is least when the counter is empty.
It may grow like a line, as the
[expected cost of a shelf](newsvendor-map.md) does: its slope then has a
limit, which no marginal reaches. A formula that overflows, as
\(\log(1 + e^{r})\) does far from zero, has no value there: write it in
a form that has one wherever a marginal may go. A value that is not a
number where a marginal goes is refused with an error.

The compilation needs Linux and a C++17 compiler, as
[compiled costs](symbolic-costs.md) do, and the result is cached on disk.

### The law of a divergence

At the optimum a point of potential \(f\) ships the mass that its
divergence asks for at the price \(q = f / \lambda\): the solution of
\(D'(r \mid a) + q = 0\), and nothing beyond the price where this solution
reaches zero. This is the law of the divergence, and it decides how the
plan is found.

| Divergence | \(D(r \mid a)\) | Law \(r(q)\) | Reaches zero |
| --- | --- | --- | --- |
| Kullback-Leibler | \(r \log(r/a) - r + a\) | \(a\, e^{-q}\) | never |
| Quadratic | \((r - a)^2 / 2\) | \(a - q\) | at \(q = a\) |
| Pearson | \((r - a)^2 / (2a)\) | \(a\, (1 - q)\) | at \(q = 1\) |
| Power, \(k = 1, 2, \dots\) | \(a\, \frac{k^2}{k+1} (r/a)^{(k+1)/k} - k r + \frac{a k}{k+1}\) | \(a\, (1 - q/k)^k\) | at \(q = k\) |
| Hellinger | \(2\, (\sqrt r - \sqrt a)^2\) | \(a / (1 + q/2)^2\) | never |
| Burg | \(r - a - a \log(r/a)\) | \(a / (1 + q)\) | never |

A law that is a sum of polynomials of \(q\) times exponentials of \(q\),
as the first four, is followed exactly by the simplex on forests of
[`"KL"` and `"L2"`](#how-it-is-solved): one solve, as for these two. The law
of a symbolic penalty is read from its expression when it has this form.
Any other divergence, as the last two, is reached through a sequence of
quadratic problems tangent to it, each solved by the same simplex: four to
six of them on the [examples](#examples) of this page.

In both cases the plan is exact and certified by the function \(D\)
itself: the potentials are checked against every pair, and the mass of
every point against its divergence. A law only tells where to look.
`plan.stats["penalty_law"]` tells whether the plan came from it, and
`plan.stats["local_problems"]` counts the quadratic problems otherwise.

`penalty_law=` gives the law by hand for a penalty written in C++ or in
Python, as `{rate: coefficients}` with the coefficients by increasing
degree of \(q\), each a number, an array over the points or a function of
the masses:

```python
kl = "[](double r, double a) { return r > 0 ? r * std::log(r / a) - r + a : a; }"
slope = "[](double r, double a) { return std::log(r / a); }"
plan = deblais.solve(x, y, masses_x, masses_y, unbalanced=0.1, penalty=kl, penalty_grad=slope,
                     penalty_law={-1.0: [lambda a: a]})       # a exp(-q)
```

A law has 8 rates at most and degree 10 at most. A wrong law costs time and
never the plan: what it leads to is refused by the function, and the
quadratic problems take over. `penalty_law=False` uses none.

In C++ the divergence is `Options::penalty_function` under
`Penalty::custom`, a function that writes \(D\), \(D'\) and \(D''\), and
its law is `Options::penalty_law`; `penalty_function_target` and
`penalty_law_target` are those of the targets when they differ.

## In C++

```cpp
deblais::Options options;
options.unbalanced = 0.1;
deblais::Plan plan = deblais::solve<2>(source, target, options);

double amount = *plan.transported_mass;
double total = plan.cost;  // penalties included
```

`MatrixOptions::unbalanced` does the same for `solveMatrix` and for
callable costs. `unbalanced_target`, in both, is the penalty of the targets
when it is not the one of the sources; `unbalanced` is then the penalty of
the sources, and either one may be infinite.

## What is checked

An unbalanced solve ends with a certificate, as the other problems do. The
returned potentials are checked with exact sums against every pair, and
against the bounds of the penalty. The total cost must equal the dual
objective. A plan whose optimality could not be confirmed is `"stalled"`.

The tests of the repository compare small problems with the linear
programming solver of SciPy, on the penalized problem itself: a plan and
its slack variables, with no bound on what an atom ships.

## Limits

- With a [penalty for each side](#a-penalty-for-each-side) of the total
  variation, every point of the cheaper side can create mass, the ones
  without mass included, and two measures on the same points are served in
  place.
- The Kullback-Leibler and quadratic penalties are solved between point
  clouds and grids, not for a cost matrix or a compiled cost, and with
  real flows. For entropic transport with a Kullback-Leibler penalty, see
  [remblais](remblais.md).
- A [penalty of your own](#a-penalty-of-your-own) is solved by `solve`
  between point clouds, with real flows, and is experimental.
- The costs are nonnegative.
- With sparse costs, only the stored routes can ship. Mass without a
  stored route stays and pays the penalty: no input is infeasible.

## Examples

With the total variation, `unbalanced_type="TV"`:

- [Cut and fill](cut-and-fill.md): how much earth to move on a building
  site, and how far, when a cubic metre spoiled or borrowed has a price.
- [Tracking particles that appear and vanish](particle-tracking.md):
  linking the detections of two frames at a price per link.
- [Dispatching rides](ride-dispatch.md): which requests to serve and with
  which drivers, when a long pickup costs more than the ride earns.

With the Kullback-Leibler penalty, `unbalanced_type="KL"`:

- [Growth of a population](population-growth.md): how many descendants
  each cell left between two snapshots.

With the quadratic penalty, `unbalanced_type="L2"`:

- [Prices between farms and towns](grain-markets.md): the prices where
  every market clears when the grain pays its freight.

With a [penalty of your own](#a-penalty-of-your-own), `penalty=`:

- [A zoo of penalties](penalty-zoo.md): what eight divergences keep of the
  same two shapes, and the law that each of them follows.
- [Growth with a ceiling](growth-ceiling.md): cells that divide once at
  most, and a penalty that no price lifts above two descendants.
- [A palette within a range](palette-range.md): color transfer between
  images of different proportions, with a penalty on one side whose limit
  is a partial transport.
- [Queues and the price of anarchy](queue-anarchy.md): a city and its
  counters, with waiting lines as penalties, at the optimum and at the
  equilibrium of Wardrop.
- [Stocks under random demand](newsvendor-map.md): warehouses and the
  newsvendor in every shop, with an expected cost as penalty, and what a
  unit is worth at each warehouse.

When the amount is known rather than a price, the examples of
[partial transport](partial-transport.md#examples) apply.

## References

Total variation:

- O. Pele, M. Werman. *Fast and robust Earth Mover's Distances.* ICCV 2009.
  [doi:10.1109/ICCV.2009.5459199](https://doi.org/10.1109/ICCV.2009.5459199).
  Transport with thresholded costs and a node that takes the excess mass.
- B. Piccoli, F. Rossi. *Generalized Wasserstein distance and its
  application to transport equations with source.* Archive for Rational
  Mechanics and Analysis 211(1), pp. 335-358, 2014.
  [doi:10.1007/s00205-013-0669-x](https://doi.org/10.1007/s00205-013-0669-x).
- F. Heinemann, M. Klatt, A. Munk. *Kantorovich-Rubinstein distance and
  barycenter for finitely supported measures: foundations and algorithms.*
  [arXiv:2112.03581](https://arxiv.org/abs/2112.03581). The penalized
  problem as a balanced transport problem with one more point on each side.

Kullback-Leibler and quadratic penalties:

- M. Liero, A. Mielke, G. Savaré. *Optimal entropy-transport problems and
  a new Hellinger-Kantorovich distance between positive measures.*
  Inventiones mathematicae 211(3), pp. 969-1117, 2018.
  [doi:10.1007/s00222-017-0759-8](https://doi.org/10.1007/s00222-017-0759-8).
  Transport with a penalty on each marginal, in general.
- L. Chizat, G. Peyré, B. Schmitzer, F.-X. Vialard. *Scaling algorithms
  for unbalanced optimal transport problems.* Mathematics of Computation
  87(314), pp. 2563-2609, 2018.
  [doi:10.1090/mcom/3303](https://doi.org/10.1090/mcom/3303). The entropic
  counterpart, which [remblais](remblais.md) follows.
- L. Chapel, R. Flamary, H. Wu, C. Févotte, G. Gasso. *Unbalanced optimal
  transport through non-negative penalized linear regression.*
  NeurIPS 2021. [arXiv:2106.04145](https://arxiv.org/abs/2106.04145).
  The two penalties without entropy, read as a nonnegative regression.
