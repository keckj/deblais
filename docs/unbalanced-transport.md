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

`unbalanced_type="TV"` names the penalty. It is the default and the only
one for now: see the [limits](#limits).

## The penalty

- The penalty is finite and nonnegative, in the unit of the costs.
  `unbalanced=0` ships nothing that has a positive cost.
- The costs must be nonnegative: a negative price would pay for shipping
  more than the masses, which is another problem. Such a cost raises a
  `ValueError`.
- `unbalanced` excludes `m`: the amount is a result here.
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

## Unbalanced or partial

Both problems choose the mass that moves, and their plans are the same
family: the unbalanced plan of penalty \(\lambda\) is a partial plan of
amount `plan.transported_mass`, and a partial plan of multiplier
\(h\) = `plan.potential_mass` is optimal for the penalty \(h / 2\).
`unbalanced=penalty` has the meaning it has in `ot.solve` of POT with
`unbalanced_type="TV"`, and the plan is the one of
`ot.partial.partial_wasserstein_lagrange` with `reg_m = 2 * penalty`.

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

## In C++

```cpp
deblais::Options options;
options.unbalanced = 0.1;
deblais::Plan plan = deblais::solve<2>(source, target, options);

double amount = *plan.transported_mass;
double total = plan.cost;  // penalties included
```

`MatrixOptions::unbalanced` does the same for `solveMatrix` and for
callable costs.

## What is checked

An unbalanced solve ends with a certificate, as the other problems do. The
returned potentials are checked with exact sums against every pair, and
against the bounds of the penalty. The total cost must equal the dual
objective. A plan whose optimality could not be confirmed is `"stalled"`.

The tests of the repository compare small problems with the linear
programming solver of SciPy, on the penalized problem itself: a plan and
its slack variables, with no bound on what an atom ships.

## Limits

- One penalty serves both sides. A problem that penalizes the sources and
  the targets differently, or one side only, is not covered.
- The penalty is the total variation. Quadratic and Kullback-Leibler
  penalties need another algorithm and are not available. For entropic
  transport with a Kullback-Leibler penalty, see [remblais](remblais.md).
- The costs are nonnegative.
- With sparse costs, only the stored routes can ship. Mass without a
  stored route stays and pays the penalty: no input is infeasible.

## Examples

- [Cut and fill](cut-and-fill.md): how much earth to move on a building
  site, and how far, when a cubic metre spoiled or borrowed has a price.
- [Tracking particles that appear and vanish](particle-tracking.md):
  linking the detections of two frames at a price per link.
- [Dispatching rides](ride-dispatch.md): which requests to serve and with
  which drivers, when a long pickup costs more than the ride earns.

When the amount is known rather than a price, the examples of
[partial transport](partial-transport.md#examples) apply.

## References

- O. Pele, M. Werman. *Fast and robust Earth Mover's Distances.* ICCV 2009.
  Transport with thresholded costs and a node that takes the excess mass.
- B. Piccoli, F. Rossi. *Generalized Wasserstein distance and its
  application to transport equations with source.* Archive for Rational
  Mechanics and Analysis 211(1), pp. 335-358, 2014.
- F. Heinemann, M. Klatt, A. Munk. *Kantorovich-Rubinstein distance and
  barycenter for finitely supported measures: foundations and algorithms.*
  arXiv:2112.03581. The penalized problem as a balanced transport problem
  with one more point on each side.
