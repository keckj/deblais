# Unbalanced transport

[Partial transport](partial-transport.md) moves a prescribed amount of mass.
Unbalanced transport puts a penalty on each marginal. With the same
total variation on both sides, every unit of mass that a source
keeps, and every unit that a target does not receive, pays a penalty
\(\lambda\). The solver chooses how much mass moves, and which.

\[
\min_{P \ge 0} \; \sum_{i,j} P_{ij} \, C_{ij}
\; + \; \lambda \sum_i \lvert r_i - a_i \rvert
\; + \; \lambda \sum_j \lvert s_j - b_j \rvert ,
\qquad r_i = \sum_j P_{ij}, \quad s_j = \sum_i P_{ij} .
\]

The source \(i\) sends \(r_i\), the sum of its row of the plan, and the
target \(j\) receives \(s_j\), the sum of its column: these are the
marginals of the plan. The two penalties are the total variations between
the marginals and the masses \(a\) and \(b\). The masses are not normalized, and their
totals need not agree.

A shipped unit saves the penalty twice, once on each side. A unit therefore
moves when it costs less than \(2\lambda\), and no shipment of the plan
costs more: \(2\lambda\) is a threshold on the costs.

The result is exact, as for balanced and partial transport: an optimal
vertex with its dual certificate, without regularization.

## Penalties and solvers

The penalty comes after the masses:
`deblais.unbalanced.solve(x, y, a, b, penalty)` charges both sides with
it, and `deblais.unbalanced.solve(x, y, a, b, penalty, penalty_target)`
gives each side its own. Below, a source of mass \(a_i\) sends
\(r_i = \sum_j P_{ij}\) and has potential \(f_i\); a target is charged the
same way, with \(s_j\), \(b_j\) and \(g_j\). Write \(q = f_i / \lambda\)
for the price of a source when its weight \(\lambda\) is positive.

<a id="three-penalties"></a>

### Penalties at a glance

| Penalty | Object | The source pays | It sends |
| --- | --- | --- | --- |
| Total variation | `deblais.TV(weight)` | \(\lambda \, \lvert r_i - a_i \rvert\) | a unit moves or stays |
| Kullback-Leibler | `deblais.KL(weight)` | \(\lambda \bigl( r_i \log \tfrac{r_i}{a_i} - r_i + a_i \bigr)\) | \(a_i \, e^{-q}\) |
| Quadratic | `deblais.L2(weight)` | \(\tfrac{\lambda}{2} \, (r_i - a_i)^2\) | \(\max(a_i - q, 0)\) |
| KL mixture | `deblais.KLMixture(weight, shares, rates, shift)` | \(\lambda D(r_i \mid a_i)\) from the shifted law | \(\max((a_i + \delta) \sum_k w_k e^{-c_k q} - \delta, 0)\) |
| By its law | `deblais.ExpSumDivergence(law, weight, offset=offset)` | \(\lambda D(r_i \mid a_i)\) from the law | \(a_i S(q) + F(q)\) until it reaches zero |
| By its function | `deblais.Divergence(function, weight)` | \(\lambda D(r_i \mid a_i)\) | a minimizer of \(q r + D(r \mid a_i)\) over \(r \ge 0\) |
| Fixed side | `deblais.Fixed()` | nothing | \(a_i\) |

- **Total variation.** Every unit that stays pays the same price, so a
  unit moves or stays: \(2\lambda\) is a threshold on the costs. Examples:
  [cut and fill](cut-and-fill.md),
  [tracking particles](particle-tracking.md) and
  [dispatching rides](ride-dispatch.md).
- **Kullback-Leibler.** Each mass is multiplied by a factor and never
  vanishes: a growth or a decay. Example:
  [the growth of a population](population-growth.md).
- **Quadratic.** Each mass changes in proportion to its price and can reach
  zero: a supply or a demand curve. Example:
  [prices between farms and towns](grain-markets.md).
- **By its law.** Give the mass held at each price as a sum of
  polynomials times exponentials. [KL mixtures and other laws](#a-divergence-given-by-its-law)
  need no compiler for the penalty.
- **By its function.** Give [a penalty of your own](#a-penalty-of-your-own)
  as a symbolic expression or a C++ lambda. This also
  works for laws outside that family, such as Hellinger and Burg.

### Source and target

The row gives the source penalty and the column the target penalty.
"Law" stands for either `KLMixture` or `ExpSumDivergence`. The table
shows how Python solves each pair with positive weights.

![Which solver takes each pair of penalties: the network simplex for TV with TV or Fixed, the forest simplex for KL or L2 alone or with Fixed, the forest simplex on the laws for a law, or KL with L2, and the tangent quadratics for every other pair](tables/penalty-pairs-light.png#only-light)
![Which solver takes each pair of penalties: the network simplex for TV with TV or Fixed, the forest simplex for KL or L2 alone or with Fixed, the forest simplex on the laws for a law, or KL with L2, and the tangent quadratics for every other pair](tables/penalty-pairs-dark.png#only-dark)

- **Network simplex**: the network simplex with reservoirs for total variation.
- **Forest simplex**: the [forest simplex](#how-it-is-solved) for `KL` or `L2`.
- **Laws**: the forest simplex follows the two [laws](#a-divergence-given-by-its-law)
  directly, or one law with a fixed side. The solver can fall back to
  tangent problems if the direct solve cannot confirm the plan.
- **Tangent quadratics**: [successive quadratic problems](#how-a-divergence-is-solved)
  with the forest simplex. This includes a `TV` paired with another kind
  of divergence and any pair with a function supplied as `Divergence`.

Two `Fixed` arguments are refused. Use `deblais.solve` for balanced transport. A total variation
with two different weights lets the cheaper side create mass:
[a penalty for each side](#a-penalty-for-each-side).

### Inputs and arithmetic

![What each solver of unbalanced transport supports: all four take point clouds, grids, dense matrices, formulas and real flows, and give PyTorch gradients; only the network simplex takes sparse matrices, integer flows and every method, gives a partial matching for unit masses and searches settings; every solver but the network simplex starts from a plan](tables/unbalanced-light.png#only-light)
![What each solver of unbalanced transport supports: all four take point clouds, grids, dense matrices, formulas and real flows, and give PyTorch gradients; only the network simplex takes sparse matrices, integer flows and every method, gives a partial matching for unit masses and searches settings; every solver but the network simplex starts from a plan](tables/unbalanced-dark.png#only-dark)

- **Flows.** `flows="auto"` uses integer flows for total variation with
  integer masses in range and real flows otherwise. `flows="integer"`
  requires eligible masses and the network simplex. With unit masses and
  one `TV` weight, each point is matched at most once. Two weights or a
  fixed side may create mass and break the matching. Auctions never run.
- **Methods.** Only geometric clouds and grids take the method settings.
  Matrices and compiled costs accept just `threads`, `flows`, `potentials`
  and `mass_tolerance` in `deblais.Options`. The tolerance only affects
  balanced transport.
- **PyTorch.** The cost has gradients in the positions, masses, weights
  and dense matrix entries where applicable. See [gradients](#gradients-with-pytorch)
  and the [conditions for a divergence](#gradients-of-a-divergence).
- **Costs.** Prices must be nonnegative. With sparse costs, each point
  with positive mass on a fixed side needs a stored route.

The examples below start with one `TV` penalty on both sides.

## A first plan

Unbalanced transport has its own module, `deblais.unbalanced`, whose
`solve` takes the penalty after the masses. Here the fourth source is far
from every target:

```python
import numpy as np
import deblais

x = np.array([0., 1., 2., 10.])
y = np.array([0.1, 1.3, 2.6])
a, b = np.ones(4), np.ones(3)

plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.1))
plan.dense()
# [[1., 0., 0.],
#  [0., 1., 0.],
#  [0., 0., 0.],
#  [0., 0., 0.]]
plan.transported_mass  # 2.0
plan.cost              # 0.4 = 0.01 + 0.09 + 0.1 * (2 + 1)
```

The three closest pairs cost 0.01, 0.09 and 0.36. With \(\lambda = 0.1\), a
pair is worth shipping below 0.2: two pairs move, two units stay on the
sources and one unit is missing on the targets. A larger penalty ships the
third pair too, and no penalty moves the outlier, since no target is left
for it:

```python
deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.2)).transported_mass   # 3.0
deblais.unbalanced.solve(x, y, a, b, deblais.TV(100.)).transported_mass  # 3.0
deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.004)).transported_mass # 0.0
```

## The penalty

- The weight is finite and nonnegative, in the unit of the costs.
  `deblais.TV(0)` ships nothing that has a positive cost.
- The costs must be nonnegative: a negative price would pay for shipping
  more than the masses, which is a different problem. A negative cost
  raises `ValueError`.
- A penalty and a prescribed mass exclude each other: here the amount is a
  result, and `mass=` belongs to `deblais.solve`.
- A second penalty applies to the targets, and `deblais.Fixed()` fixes a
  side: see [a penalty for each side](#a-penalty-for-each-side).
- Omitted masses are uniform probabilities, of total one on each side.
- The options go in one object, as for every solve:
  `options=deblais.Options(threads=4)`. `flows="integer"` needs integer
  masses; `flows="auto"` uses integer flows for such inputs and real flows
  otherwise. `mass_tolerance` applies to balanced transport only and has no
  effect here.
- With all routes allowed, a large penalty ships all it can, \(\min(\sum_i a_i,
  \sum_j b_j)\): this is the partial plan of that amount, and the balanced
  plan when the totals agree. Past the largest cost, the penalty only adds
  \(\lambda \, \lvert \sum_i a_i - \sum_j b_j \rvert\) to the cost.

## What the plan holds

`plan.cost` is the whole objective, penalties included, and
`plan.transported_mass` is the amount \(m\) that moved. Since no point
ships or receives more than its mass, the cost splits into two parts:

```python
left = a.sum() + b.sum() - 2 * plan.transported_mass  # mass that stays, both sides
penalties = 0.1 * left                                # at the weight of the penalty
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

- a source that keeps part of its mass has \(f_i = \lambda\): one more
  unit there would also stay, and pay the penalty;
- a source that ships all its mass has \(f_i \le \lambda\). A negative
  value means that more mass there would lower the cost, by serving a target
  that pays the penalty or by replacing a longer shipment;
- a pair that ships mass satisfies \(C_{ij} = f_i + g_j \le 2\lambda\).

```python
plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.1))
plan.f  # [0.1, 0.1, 0.1, 0.1]
plan.g  # [-0.09, -0.01, 0.1]
```

Where the optimal cost has a corner, as with these unit masses, the
potentials are subgradients and several choices are valid.
`plan.potential_mass` is `None`: the price of mass is given, \(2\lambda\).
With `deblais.Options(potentials=False)` the potentials are `None` too.

## A penalty for each side

A second penalty, after the first, applies to the targets:
`deblais.TV(λs)` for the sources, then `deblais.TV(λt)`.

\[
\min_{P \ge 0} \; \sum_{i,j} P_{ij} \, C_{ij}
\; + \; \lambda_s \sum_i \Bigl| \sum_j P_{ij} - a_i \Bigr|
\; + \; \lambda_t \sum_j \Bigl| \sum_i P_{ij} - b_j \Bigr| .
\]

A shipped unit saves one penalty on each side, so a unit moves when it
costs less than \(\lambda_s + \lambda_t\). Two prices also open a second
way to serve the side that pays more. Say the targets do,
\(\lambda_t > \lambda_s\): a unit missing at a target costs \(\lambda_t\),
or else the cost from its nearest source plus \(\lambda_s\), if that source
ships one unit more than its mass. Hence:

- the side that pays more never holds more than its masses;
- the side that pays less may: a target closer than
  \(\lambda_t - \lambda_s\) to a source is served in full, with mass that
  the source does not have;
- `deblais.Fixed()` in place of a penalty fixes its side: its marginal is
  then its masses, as in balanced transport, and the other side gains or
  loses what it takes, at its price. At most one side is fixed: two fixed
  sides are balanced transport, `deblais.solve`.

```python
b = np.array([1., 1., 2.])  # the third target asks for two units

plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(0.1), deblais.TV(0.5))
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
its penalty, 0.1, as the outlier's unit does for staying. With
`deblais.TV(0.1)` alone, the third pair costs 0.36, more than
\(2\lambda\), and nothing reaches that target. With
`deblais.TV(0.1), deblais.Fixed()` the targets are fixed, and the plan is
the same here: every target is served, whatever it costs.

- **What the plan holds.** `plan.transported_mass` is the mass of the
  plan, created units included. The two penalties are read on the
  marginals: `abs(plan.dense().sum(1) - a).sum()` is what the sources pay
  for, and `abs(plan.dense().sum(0) - b).sum()` what the targets pay for.
- **Potentials.** Each side has its own bound: \(\lvert f_i \rvert \le
  \lambda_s\) and \(\lvert g_j \rvert \le \lambda_t\). A point that keeps
  mass has the penalty of its side as potential, and a point that holds
  more than its mass has the opposite, \(f_i = -\lambda_s\) above.
- **Gradients.** With PyTorch, the derivative of the cost with respect to
  each penalty is the total variation of its side. A fixed side has none.
- **Points without mass.** A point on the cheaper side is a place where
  mass can appear, whatever its own mass: an empty source close to a target
  serves it. Leave such points out of the cloud if they must not.
- **Same support.** Between two measures on the same points, such as two
  images on one grid, every missing unit can appear where it is missing,
  at the smaller price. The plan is then that of the smaller penalty
  alone, completed in place: the two prices only matter between different
  supports.
- **Where it applies.** Point clouds, grids, dense and sparse cost matrices
  and compiled costs, with every method and with integer flows. With sparse costs, a
  fixed side needs a stored route to each of its masses.

The problem is solved exactly, by the same solver. When the targets pay
more, a target at cost \(d_j\) from its nearest source can lower each of
its costs by \(\delta_j = \min(d_j, \, \lambda_t - \lambda_s)\). What
remains is the problem with penalty \(\lambda_s\) alone, whose plan is then
completed by the units that the nearest sources create. The potentials are
shifted back, and the certificate is checked on the original costs.

## Unbalanced or partial

For nonnegative costs and the same total variation on both sides, the
two problems give one family of plans. The unbalanced plan of penalty \(\lambda\) is a partial plan of amount
`plan.transported_mass`, and a partial plan of multiplier
\(h\) = `plan.potential_mass` is optimal for the penalty \(h / 2\).
`deblais.TV(penalty)` means the same as `unbalanced=penalty` in POT's
`ot.solve` with `unbalanced_type="TV"`, and the plan is that of
`ot.partial.partial_wasserstein_lagrange` with `reg_m = 2 * penalty`.

A [penalty for each side](#a-penalty-for-each-side) has no partial
counterpart: a partial plan never holds more than the masses.

- Use `deblais.solve(..., mass=...)` when the amount is known: the number
  of pairs to match, the bikes a crew can move in one night
  ([example](bike-rebalancing.md)).
- Use `deblais.unbalanced.solve` when a price is known: the largest cost
  of a shipment worth making, such as the square of the largest
  displacement of a particle between two frames
  ([example](particle-tracking.md)). One solve replaces the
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

plan = deblais.unbalanced.solve(x, y, a, torch.ones(3), deblais.TV(penalty))
plan.cost.backward()
x.grad        # [-0.2, -0.6, 0., 0.]: 2 (x - y) on the sources that ship
a.grad        # plan.f
penalty.grad  # 3.0 = 4 + 3 - 2 * 2
```

The mass gradients need the potentials, which are returned by default
(`potentials=True`). With a dense PyTorch cost, the gradient of
`solve_matrix` with respect to the cost is the plan.

## Methods

For total variation on geometric clouds or grids, the methods of
[partial transport](partial-transport.md) apply, all of them exact.

- `"line"`, for points on a line and \(p \ge 1\), prices the arcs along the
  sorted points;
- `"simplex"` solves the whole problem by the network simplex;
- `"multiscale"` starts it from the plan of coarser clouds, and
  `"decomposition"` improves this start cell by cell before the last solve.

The coarse levels and the cells solve unbalanced problems with the same
penalty: the penalties of the points add up over the cells, so each cell
chooses its own amount. The last solve, on all the points, certifies the
plan. `method="auto"` follows the rules of partial transport, as
`recipe(dim, n, m, unbalanced=True)` reports: the multiscale start on a
line or below 4,000 active points on the larger side, the decomposition
otherwise. The cost matrix is never stored. With equal weights, points
without mass are left out. A point on a cheaper side can still create mass.

| Points (2D, unit masses) | Balanced | Partial, 80% | Unbalanced, \(\lambda = 0.002\) | Unbalanced, \(\lambda = 0.05\) |
| --- | --- | --- | --- | --- |
| 8000 | 1.4 s | 0.9 s | 1.1 s | 2.0 s |
| 32000 | 3.4 s | 2.6 s | 4.6 s | 8.3 s |

Uniform points in the unit square, the targets shifted by 0.05 on both
axes, 8 threads. The larger penalty ships 98% of the mass.

## Kullback-Leibler and quadratic penalties

`deblais.KL` and `deblais.L2` replace the total variation of each
marginal by another measure of its distance to the given masses. With
\(r = P \mathbf{1}\) the marginal of the sources and \(s = P^T \mathbf{1}\)
the one of the targets:

\[
\min_{P \ge 0} \; \sum_{i,j} P_{ij} \, C_{ij}
\; + \; \lambda \, D(r \mid a) \; + \; \lambda \, D(s \mid b).
\]

The two choices of divergence are

$$
D(r \mid a) =
\begin{cases}
\sum_i \bigl( r_i \log \tfrac{r_i}{a_i} - r_i + a_i \bigr) & \text{Kullback-Leibler,} \\[2pt]
\tfrac{1}{2} \sum_i (r_i - a_i)^2 & \text{quadratic.}
\end{cases}
$$

The same four points as [above](#a-first-plan), with the same penalty:

```python
x = np.array([0., 1., 2., 10.])
y = np.array([0.1, 1.3, 2.6])
a, b = np.ones(4), np.ones(3)

plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1))
plan.dense().round(4)
# [[0.9512, 0.    , 0.    ],
#  [0.    , 0.6376, 0.    ],
#  [0.    , 0.    , 0.1653],
#  [0.    , 0.    , 0.    ]]
plan.transported_mass  # 1.754
plan.cost              # 0.349, penalties included

plan = deblais.unbalanced.solve(x, y, a, b, deblais.L2(0.1))
plan.dense().round(4)
# [[0.95, 0.  , 0.  ],
#  [0.  , 0.55, 0.  ],
#  [0.  , 0.  , 0.  ],
#  [0.  , 0.  , 0.  ]]
plan.transported_mass  # 1.5
```

Where the total variation ships a pair or leaves it, these two ship part
of it, less as the pair costs more. Under the Kullback-Leibler penalty
each source of positive mass ships some: \(e^{-0.05}\), \(e^{-0.45}\) and \(e^{-1.8}\) here,
and even the outlier ships about \(10^{-237}\) to the last target. Under the quadratic penalty the
amount falls linearly and reaches zero: the third pair, which costs 0.36,
ships nothing.

### Reading the quadratic penalty

Under the quadratic penalty, a potential is a price and the marginal is a
straight line of it. A source of mass \(a_i\) and potential \(f_i\) sends
\(r_i = \max(a_i - f_i / \lambda, \, 0)\): a supply curve of slope
\(1 / \lambda\), where each unit of price takes \(1 / \lambda\) of mass
away until none is left. With one penalty on both sides, a pair that costs
\(C\) splits it evenly, \(f = g = C / 2\), and ships \(1 - C / (2 \lambda)\):
0.95 and 0.55 above, and nothing past \(C = 2 \lambda = 0.2\). This is the
threshold of the total variation, but the amount falls to it linearly
instead of in one step. Three things set it apart from the other
penalties:

- **A point may move more than its mass.** A negative potential is a
  demand: the point then sends or receives more than it holds. With one
  target of mass 3 at 0.05 instead of the three above, the first source
  sends 1.99, twice its mass, and the target receives less than its 3.
  The total variation never does this with one weight, and the
  Kullback-Leibler penalty does it in proportion to the mass.
- **A point without mass takes part.** At \(a_i = 0\) it still sends
  \(-f_i / \lambda\) when its price is negative, where the Kullback-Leibler
  penalty leaves it out.
- **The weight is tied to the unit of mass.** Multiplying every mass by
  \(c\) is the same problem as multiplying \(\lambda\) by \(c\): the
  penalty counts units, not shares. With the masses above ten times larger,
  `deblais.L2(0.1)` moves 27.7 instead of 15, and `deblais.L2(0.01)` gives
  the first plan ten times larger. The Kullback-Leibler plan only scales
  with the masses. [Leaving the concert](concert-exit.md) uses this to make
  a stop pay for the number of riders it is off by, whatever its size, and
  [prices between farms and towns](grain-markets.md) reads the potentials
  as market prices.

### What the plan holds

The plan is sparse, like every plan of the library: its arcs form a
forest, with at most one arc fewer than there are points. `plan.cost`
includes the two penalties and `plan.transported_mass` is the amount that
moves.

The potentials are the dual solution. They satisfy
\(f_i + g_j \le C_{ij}\), with equality on the arcs, and the marginals
follow them:

| | Kullback-Leibler | Quadratic |
| --- | --- | --- |
| A source sends | \(r_i = a_i \, e^{-f_i / \lambda}\) | \(r_i = \max(a_i - f_i / \lambda, \, 0)\) |
| It sends nothing | never, with a mass | when \(f_i \ge \lambda \, a_i\) |
| Cost, from the potentials | \(\lambda \sum_i a_i \bigl( 1 - e^{-f_i / \lambda} \bigr) + \dots\) | \(\sum_i \bigl( a_i t_i - \tfrac{t_i^2}{2 \lambda} \bigr) + \dots\) |

Here \(t_i = \min(f_i, \lambda a_i)\). Add the same expression for the
targets with \(g\) and \(b\). A positive potential
means that the point sends less than its mass, a negative one that it
sends more: under both penalties a marginal may exceed the given masses,
which a single total variation penalty never allows. The masses are not
normalized.

- Under the Kullback-Leibler penalty, a point without mass ships nothing,
  whatever the price: such points are left out of the solve, and their
  potential is the largest that the other side allows. When a whole side
  has no mass, the plan is empty and its cost is the penalty on the masses
  of the other side. No finite potential destroys a mass under this
  penalty, so the returned potentials are the limits: \(+\infty\) on the
  side that holds mass, \(-\infty\) on the other.
- Under the quadratic penalty, a point without mass may still receive or
  send some, and is kept.
- As the penalty grows, the plan tends to the balanced one if the totals
  agree, and its cost to the balanced cost.

### One penalty per side

Here too a second penalty applies to the targets, and `deblais.Fixed()`
fixes a side: its marginal is then its masses, as in balanced transport,
and only the other side gains or loses mass.

```python
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1), deblais.Fixed())
plan.dense().sum(0)  # [1., 1., 1.]: every target is served
plan.dense().sum(1).round(4)  # [1., 1., 1., 0.]
plan.g               # [0.01, 0.09, 0.36]
```

- At most one side is fixed. With a fixed side, the totals need not agree:
  the free side adapts.
- A penalty of zero makes its side free of charge: each point of the other
  side then deals with its closest point alone, and its potential is the
  cost between them.
- The total variation also takes two penalties, with another meaning for
  the side that pays less: [a penalty for each side](#a-penalty-for-each-side).

The two sides may also use two kinds of penalty, each with its own weight:

```python
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1), deblais.TV(0.5))
plan.dense().sum(1).round(4)  # [1., 1., 1., 0.]: the outlier stays, and pays 0.1 under Kullback-Leibler
plan.cost            # 0.56 = 0.01 + 0.09 + 0.36 + 0.1
```

Such a plan is solved as [two divergences](#a-penalty-of-your-own) that
the library ships precompiled, with the same certificate. `unbalanced.tune`
has nothing to choose there and refuses it.

[The growth of a population](population-growth.md) fixes the targets, and
[the prices between farms and towns](grain-markets.md) gives each side its
own slope.

### Gradients

`plan.cost` is differentiable with respect to the positions, the masses
and the penalties, also when the two sides pay different penalties. The
gradient with respect to a mass is what one more unit would add to the
cost: \(\lambda (1 - e^{-f_i/\lambda})\) or \(\min(f_i, \lambda a_i)\), and
\(f_i\) on a fixed side. The gradient with respect to a penalty is the
divergence \(D\) of its side, or of both sides when one penalty serves
both.

```python
x = torch.tensor([0., 1., 2., 10.], dtype=torch.float64, requires_grad=True)
y = torch.tensor([0.1, 1.3, 2.6], dtype=torch.float64)
a = torch.ones(4, dtype=torch.float64, requires_grad=True)
penalty = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)

plan = deblais.unbalanced.solve(x, y, a, torch.ones(3, dtype=torch.float64), deblais.L2(penalty))
plan.cost.backward()
x.grad        # [-0.19, -0.33, 0., 0.]
a.grad        # [0.005, 0.045, 0.1, 0.1]
penalty.grad  # 1.705
```

### How it is solved

These two penalties are not linear, so the network simplex of the total
variation does not apply. The solver is the forest simplex, the simplex on
forests of Agazzotti, Chambolle and Royer
([arXiv:2610.13847](https://arxiv.org/abs/2610.13847)). It keeps a
spanning forest of arcs, on which the potentials and the flows follow in
closed form from one number per tree, and pivots arcs in and out until no
pair violates \(f_i + g_j \le C_{ij}\).

On large clouds it starts from a balanced transport between the marginals
that a prediction of the potentials asks for, and the pivots finish the
work. Under `deblais.KL`, in the plane, with the squared distance and from
32,768 points in all, the prediction is the potentials of the same problem
with one point per grid cell, which is closer to the plan when the penalty
lets go of much mass. At the end, the search for violated pairs covers
every pair: the returned plan is `"optimal"` when none is left, `"stalled"`
otherwise. The cost matrix is never stored.

- One method and real flows, as the [table above](#inputs-and-arithmetic)
  says: `deblais.Options(method=...)` other than `"auto"`, and
  `flows="integer"`, are refused; the options of the other methods are
  ignored. The C++ `solve` and `solveMatrix` take these penalties too.
- The search for violated pairs is fastest for \(p = 2\) in dimensions
  1 to 3. Above `deblais.max_dim` in Python, use the default squared
  distance or [give the cost as a formula](symbolic-costs.md).

### On a matrix of costs

`unbalanced.solve_matrix` takes these two penalties on a dense matrix of
nonnegative costs, which need not come from any geometry. The forest
simplex is the same; the search for violated pairs reads the matrix, and
the default start is an empty forest. A [previous plan](#starting-from-a-plan)
can supply its arcs.

```python
import numpy as np
import deblais

C = np.array([[1., 36.], [9., 4.]])
a = b = np.array([.5, .5])
plan = deblais.unbalanced.solve_matrix(C, a, b, deblais.KL(5.))
plan.mass  # [0.4524, 0.3352]: 0.5 exp(-0.1) and 0.5 exp(-0.4), each source to the target in front of it
plan = deblais.unbalanced.solve_matrix(C, a, b, deblais.L2(5.))
plan.mass  # [0.4, 0.1]
```

The target penalty, the gradients and a
[penalty of your own](#a-penalty-of-your-own) work as with `solve`. In C++,
`MatrixOptions` holds `penalty` and `penalty_function` as `Options` does,
and `solveMatrix` reads them on a `DenseMatrix`.

A [compiled formula](symbolic-costs.md),
`unbalanced.solve(x, y, a, b, penalty, cost=...)`, or a callable cost in
C++, `solveCost`, is solved the same way without the matrix, in memory of
the size of the clouds. A formula that grows with each \(|x_k - y_k|\),
like the one below, is priced by boxes of targets, as two clouds are. Any
other formula or callable is evaluated pair by pair at each full pricing
pass (a few to a few tens per solve), and between passes the solver pivots
on a pool of the best arcs of each source.

```python
x = np.array([[0., 0.], [2., 1.]])
y = np.array([[1., 0.], [3., 2.]])
u, v = deblais.symbols(2)
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(5.), cost=abs(u[0] - v[0]) + abs(u[1] - v[1]))
```

### In C++

```cpp
deblais::Options options;
options.penalty = deblais::Penalty::kullback_leibler;  // or Penalty::quadratic
options.unbalanced = 0.1;  // both sides, or the sources alone when the targets have their own:
options.unbalanced_target = std::numeric_limits<double>::infinity();  // here, fixed to their masses
deblais::Plan plan = deblais::solve<2>(source, target, options);
```

## A divergence given by its law

Beyond KL and the quadratic penalty, a divergence can be given by its law:
the mass \(r(q)\) that a point holds at each price \(q = f / \lambda\),
where \(f\) is its potential and \(\lambda\) the weight. For a point of
mass \(a > 0\), the law can be a sum of polynomials times exponentials.

$$
r(q) = a\, S(q) + F(q), \qquad
S(q) = \sum_j P_j(q)\, e^{\mu_j q}, \quad
F(q) = \sum_j Q_j(q)\, e^{\mu_j q}.
$$

The formula applies until the marginal reaches zero, after which the point
holds nothing. At the price \(q\)
where the point holds \(r\), the divergence is
\(D(r \mid a) = \int_0^q (r(t) - r)\, dt\).
The forest simplex can follow the law directly and check the plan with
the function derived from it. Neither step needs a compiler for the
penalty. `plan.stats["penalty_law"]` tells whether the direct solve gave
the plan. In that case `plan.stats["local_problems"]`, the number of
problems solved, is one.

`deblais.KLMixture(weight, shares=(1.0,), rates=(1.0,), shift=0.0)`
splits the mass into shares \(w_k\), each charged \(\mathrm{KL}/c_k\).
Give one positive rate per positive share. The shares are normalized and
equal rates merged. There can be eight distinct rates, or seven with a
positive shift. A large rate is soft, a small one is stiff. A firm
core and a soft fringe, nine tenths of the mass that hold and one tenth
that comes and goes ten times more easily:

```python
firm = deblais.KLMixture(0.1, shares=(0.9, 0.1), rates=(1, 10))
plan = deblais.unbalanced.solve(x, y, penalty=firm)
```

For a nonnegative shift \(\delta\) the marginal is

$$
r(q) = \max\left((a + \delta) \sum_k w_k e^{-c_k q} - \delta, 0\right).
$$

With one rate \(c\), the divergence is
\(\mathrm{KL}(r + \delta \mid a + \delta) / c\). A positive shift makes
the slope at zero finite. The point empties at potential
\((\lambda / c) \log(1 + a / \delta)\).

`deblais.ExpSumDivergence(law, weight=1.0, *, offset=None)` takes \(S\)
as `law` and \(F\) as `offset` (zero by default). Each dictionary maps a
rate to a coefficient or a list of coefficients, lowest degree first.
For example, the following laws give KL, Pearson and the quadratic
penalty on positive reference masses.

```python
kl = deblais.ExpSumDivergence({-1: [1]}, 0.1)
pearson = deblais.ExpSumDivergence({0: [1, -1]}, 0.1)
quadratic = deblais.ExpSumDivergence({0: [1]}, 0.1, offset={0: [0, -1]})
```

There are at most eight distinct rates across both dictionaries, with
degrees at most ten. The law must have \(S(0) = 1\) and \(F(0) = 0\)
and decrease with the price while positive for every mass. The constructor
checks the slope on a sample of masses and prices. The gradients of the
positive masses and of the weight follow from the law, as for
[a divergence of your own](#gradients-of-a-divergence).

In C++, use `deblais::ExpSumDivergence` or its `kl_mixture` factory and
pass `function()` as `Options::penalty_function` under `Penalty::custom`.
Keep the law alive through the solve and any subsequent certificate check.
See the [C++ example](cpp.md#solving).

## A penalty of your own

`deblais.Divergence(function, weight)` is a divergence \(D(r \mid a)\) of
your own, in place of the penalties above: the plan pays
\(\lambda \sum_i D(r_i \mid a_i)\) on its side, where \(r_i\) is the mass
that a point ships and \(a_i\) the mass it has. The weight \(\lambda\) is
the second argument, one when omitted. A second divergence applies to the
targets, [as above](#one-penalty-per-side), and `deblais.Fixed()` fixes a
side.

```python
import symox

masses_x, masses_y = np.ones(len(x)), np.ones(len(y))
r, a = deblais.penalty_symbols()               # Symox symbols
hellinger = 2 * (symox.sqrt(r) - symox.sqrt(a)) ** 2

plan = deblais.unbalanced.solve(x, y, masses_x, masses_y, deblais.Divergence(hellinger, 0.1))
plan.status  # "optimal"
```

The divergence is given in one of two forms:

- an expression of `deblais.penalty_symbols()`, as above: it is
  differentiated symbolically and compiled to native code;
- a C++17 lambda in a string,
  `"[](double r, double a) { return ...; }"`, with its derivative in
  \(r\) as `grad=`, and optionally its second derivative as `hess=`.

For every \(a > 0\), \(D\) must be convex in \(r\), with a slope that does
not decrease and becomes positive. It need not be smooth, nor be defined
for every mass:

- it may have linear pieces, as the Huber function does past some mass:
  the masses of a piece share one price, and the plan chooses among them;
- it may have corners, as the total variation \(|r - a|\) does: at a
  corner, give any slope between those of its two sides;
- it may have a ceiling, a mass beyond which \(D\) has no value, reached
  with a finite slope or with one that goes to infinity, as in the
  [entropy of a range](palette-range.md): no marginal passes it. The
  ceiling may lie below the mass \(a\) of the point;
- it may have a floor, a mass above zero below which \(D\) has no value:
  every point of that side then receives at least that much. Return an
  infinite value (`HUGE_VAL`) outside the range.

When the ranges of the two sides share no total mass, with a floor on one
side above the ceilings of the other, there is no plan, and `solve` raises
an error before computing anything.

The minimum of \(D\) need not be at \(r = a\): the
[queue of a counter](queue-anarchy.md) is least when the counter is empty.
\(D\) may grow linearly, as the
[expected cost of a shelf](newsvendor-map.md) does: its slope then has a
limit, which no marginal reaches. A formula that overflows, as
\(\log(1 + e^{r})\) does far from zero, has no value there: write it in a
form that has one wherever a marginal may go. A value that is not a number
where a marginal may go raises an error.

Symbolic expressions and C++ lambdas need Linux and a C++17 compiler, as
[compiled costs](symbolic-costs.md) do. The kernels are cached on disk.
For a C++ lambda, when you omit `hess`, the solver estimates the
curvature from `grad`.

### Gradients of a divergence

`plan.cost` is differentiable with respect to the positions, the costs,
the masses and the weights, for a divergence as for the penalties above,
and for two sides that pay different penalties. At the marginal \(r\) of
the plan, the gradient with respect to the weight of a side is
\(\sum_i D(r_i \mid a_i)\) over its points, and the gradient with respect
to a mass is \(\lambda\, \partial_a D(r_i \mid a_i)\):

```python
import torch

x = torch.tensor([0., 1., 2., 10.], dtype=torch.float64, requires_grad=True)
y = torch.tensor([0.1, 1.3, 2.6], dtype=torch.float64)
masses = torch.ones(4, dtype=torch.float64, requires_grad=True)
weight = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)

plan = deblais.unbalanced.solve(x, y, masses, torch.ones(3, dtype=torch.float64),
                                deblais.Divergence(hellinger, weight), deblais.KL(1.))
plan.cost.backward()
x.grad       # [-0.198, -0.553, -0.867, 0.0002]
masses.grad  # [0.0009, 0.008, 0.03, 0.199]
weight.grad  # 2.034
```

A symbolic expression gives \(\partial_a D\) symbolically. A C++ lambda
gives it as `grad_a=`, as a C++ lambda; without it, the
gradient of the masses of its side raises an error, and that of its weight
does not. The gradient of the mass of a point without mass raises an
error: what a little mass there would cost depends on \(D\) near
\((0, 0)\) as a whole. To decide whether a point without mass can
participate, the solver tests whether \(D(1 \mid 0)\) is finite. If it
is, as for total variation, a power of \(r - a\) or squared Hellinger
distance, the point may receive mass. Otherwise it is left out, as for KL.
The native laws `KLMixture` and `ExpSumDivergence` take positive reference
masses and skip zero masses, even with an offset. Use `L2` itself if an
empty point should participate under a quadratic penalty.

### How a divergence is solved

At the optimum, a point of potential \(f\) ships the mass that its
divergence asks for at the price \(q = f / \lambda\). It minimizes
\(D(r \mid a) + q r\) on the allowed range. At a smooth interior point
this gives \(D'(r \mid a) + q = 0\). The resulting marginal as a function
of price is the law of the divergence. The table gives its positive part.
After it reaches zero the point holds nothing.

| Divergence | \(D(r \mid a)\) | Law \(r(q)\) | Reaches zero |
| --- | --- | --- | --- |
| Kullback-Leibler | \(r \log(r/a) - r + a\) | \(a\, e^{-q}\) | never |
| Quadratic | \((r - a)^2 / 2\) | \(a - q\) | at \(q = a\) |
| Pearson | \((r - a)^2 / (2a)\) | \(a\, (1 - q)\) | at \(q = 1\) |
| Power, \(k = 1, 2, \dots\) | \(a\, \frac{k^2}{k+1} (r/a)^{(k+1)/k} - k r + \frac{a k}{k+1}\) | \(a\, (1 - q/k)^k\) | at \(q = k\) |
| Hellinger | \(2\, (\sqrt r - \sqrt a)^2\) | \(a / (1 + q/2)^2\) for \(q > -2\) | never |
| Burg | \(r - a - a \log(r/a)\) | \(a / (1 + q)\) for \(q > -1\) | never |

[`deblais.KL` and `deblais.L2`](#how-it-is-solved) follow theirs with a
single forest simplex. A function given to `deblais.Divergence` uses a
sequence of quadratic problems tangent to it, each solved by the same
simplex: four to six of them on the [examples](#examples) of this page.

A large problem does not build its first quadratic problem at the given
masses, which are far from the plan when the plan lets go of much of them.
From 32,768 points in all, with the squared distance and in dimension 3 at
most, the same problem is first solved with one point per grid cell, on
the divergence itself. Its potentials, carried over to the points, start
the sequence, and two or three quadratic problems often end it. A
[plan supplied as a start](#starting-from-a-plan) replaces this prediction.

The plan is exact and certified by \(D\) itself: the potentials are
checked against every pair, and the mass of every point against its
divergence. `plan.stats["local_problems"]` counts the quadratic problems.

In C++ the divergence is `Options::penalty_function` under
`Penalty::custom`, a function that writes \(D\), \(D'\) and \(D''\);
`penalty_function_target` holds that of the targets when it differs.

## Starting from a plan

Close problems often come in a series: the same clouds under a weight that
changes, masses that move a little, the steps of an optimization. The
forest simplex can start each solve from the previous plan, even for
mixed pairs such as `TV` with `KL`. Pass a `Plan` as `start=` to use
its arcs in place of the solver's prediction. The optimum is unchanged.
When several plans tie, their arcs can differ.

```python
x, y = np.array([0., 1., 2., 10.]), np.array([0.1, 1.3, 2.6])
a, b = np.ones(len(x)), np.ones(len(y))
before = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.05))
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.0505), start=before)
```

The plan may come from other masses, another weight or another penalty, as
long as its indices refer to the current points. Only `source` and
`target` are used. Arcs to points left out of the new problem, such as
zero masses under `KL`, are dropped. `deblais.unbalanced.solve_grid`
takes the same argument with row-major flat cell indices, and
`deblais.unbalanced.solve_matrix` takes it for a dense matrix.
Balanced and partial solves and the network simplex for `TV` do not
take a start. For compiled costs see [the restrictions](symbolic-costs.md#evaluation-and-cache).

How much faster a solve from the plan is, on 50,000 points on each side in
the plane, under the squared distance, with 4 threads (median of 3
seeds). The clouds overlap, or are shifted by 0.3 of their width; the
masses move by up to the given share, each on its own:

| Change            | KL, overlap | KL, shifted | KLMixture, overlap | KLMixture, shifted |
| ----------------- | ----------- | ----------- | ------------------ | ------------------ |
| masses, 1%        | 5.2         | 6.2         | 4.1                | 9.5                |
| masses, 5%        | 2.9         | 3.5         | 2.9                | 7.2                |
| weight, +1%       | 4.3         | 3.2         | 3.8                | 6.5                |
| weight, +5%       | 2.7         | 1.4         | 2.6                | 2.8                |
| weight, +20%      | 1.3         | 1.0         | 1.5                | 1.7                |
| weight, +50%      | 0.9         | 0.9         | 1.0                | 1.0                |

`KLMixture` has the shares and rates of the
[example above](#a-divergence-given-by-its-law), `shares=(0.9, 0.1)` and
`rates=(1, 10)`, and a weight of 0.05, as `KL`. Under `L2` with a weight of 0.5/n the solve
takes a tenth of a second, and starting from the plan saves about a
quarter of it. When the problems are far apart, such as a weight changed
by a fifth or more, the prediction of a solve alone is closer to the plan
than the old plan is. With `KL` on both sides in the plane, squared costs and at least 32,768
active points in all,
the solver checks the mended forest of the plan against a coarse
prediction, and when they are far apart it drops the plan and solves as it
would alone: such a solve takes about 5% longer than alone, instead of up
to three times longer. Start from a plan when the problems differ by a few
percent.

In C++, `Options::start_source` and `Options::start_target` hold the arcs,
as `Plan::source` and `Plan::target` give them; `MatrixOptions` has the
same fields.

## In C++

```cpp
deblais::Options options;
options.unbalanced = 0.1;
deblais::Plan plan = deblais::solve<2>(source, target, options);

double amount = *plan.transported_mass;
double total = plan.cost;  // penalties included
```

`MatrixOptions::unbalanced` does the same for `solveMatrix` and for
callable costs. In both, `unbalanced_target` is the target penalty when it
differs from the source penalty; `unbalanced` is then the source penalty,
and either may be infinite.

## What is checked

The solver checks the dual constraints and the conditions on each
marginal. If it cannot confirm optimality it returns `"stalled"`.

For geometric costs the [independent certificate](python.md#certificates)
in the development version can check the result again. Supply the same points, masses, exponent and
penalties, including the target penalty when it differs.

```python
penalty = deblais.KLMixture(0.1, shares=(0.9, 0.1), rates=(1, 10))
plan = deblais.unbalanced.solve(x, y, a, b, penalty, deblais.Fixed())
check = deblais.unbalanced.certify(plan, x, y, a, b, penalty, deblais.Fixed())
print(check.gap, check.conditional, check.optimal())
```

In C++ use `deblais::certify<D>(source, target, plan, options)`.
Both checks need finite potentials. They repair the potentials on every
pair and measure the gap to the resulting dual bound. `TV`, `KL`, `L2`
and unshifted KL mixtures have closed forms. For a shifted mixture, a
general law or a function of your own, the check relies on the values
and slopes of the function and sets `conditional`. See the
[C++ reference](cpp.md#partial-and-unbalanced-plans).

For total variation the repository tests compare small problems with the
linear programming solver of SciPy, on the penalized problem itself: a plan and its slack
variables, with no bound on what a point ships.

## Limits

- With a total variation [penalty for each side](#a-penalty-for-each-side),
  every point on the cheaper side can create mass, points without mass
  included, and two measures on the same points are served in place.
- Every penalty other than the total variation is solved with real flows
  and not on a sparse matrix: [inputs and arithmetic](#inputs-and-arithmetic).
  For entropic transport with a Kullback-Leibler penalty, see
  [remblais](remblais.md).
- The costs are nonnegative.
- With sparse costs, only the stored routes can ship. Mass without a
  stored route stays and pays the penalty, except on a fixed side, where
  every mass needs a route.

## Examples

With the total variation, `deblais.TV`:

- [Cut and fill](cut-and-fill.md): how much earth to move on a building
  site, and how far, when a cubic metre spoiled or borrowed has a price.
- [Tracking particles that appear and vanish](particle-tracking.md):
  linking the detections of two frames at a price per link.
- [Dispatching rides](ride-dispatch.md): which requests to serve and with
  which drivers, when a long pickup costs more than the ride earns.

With the Kullback-Leibler penalty, `deblais.KL`:

- [Growth of a population](population-growth.md): how many descendants
  each cell left between two snapshots.

With the quadratic penalty, `deblais.L2`:

- [Prices between farms and towns](grain-markets.md): the prices where
  every market clears when the grain pays its freight.

With a [penalty of your own](#a-penalty-of-your-own), `deblais.Divergence`:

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
