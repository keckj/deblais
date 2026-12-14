# About the certificate

`certify` checks a plan without trusting the solver that produced it. From
the clouds, the masses and the penalties you pass, it recomputes the
objective, prices the pairs of points against the potentials of the plan,
and bounds the cost of putting back any hard constraint the plan misses.
It returns one verdict, `optimal(tol)`, together with the numbers behind
it. This page explains what that verdict promises, why it sometimes refuses
a plan that is in fact optimal, and what the other numbers are for. The
calls themselves are listed in [Concepts](concepts.md#certificates), the
fields in the [Python](python.md#certificates) and
[C++](cpp.md#certificates) references.

## What `optimal()` promises

`optimal(tol)` answers one question: can this plan be proven within `tol`
of the optimum, for the problem exactly as you stated it in doubles? When
it returns true:

- the plan, or the plan after a repair costing at most `repair_cost`, is
  feasible: it meets the fixed marginals, the capacities and the
  transported amount;
- the objective of that feasible plan exceeds a lower bound of the optimum
  by at most `strict_gap`, and `strict_gap <= tol`;
- `plan.cost` differs from the recomputed objective by at most
  `strict_cost_error <= tol`;
- the marginal errors, total and per point, are at most `tol`.

The gaps and cost errors are relative to the recomputed `primal` when it is
positive, and absolute otherwise. The lower bound is the dual value of the
plan's potentials once their pair violations are removed. No plan costs
less than nothing under the built-in penalties, so for a partial or
unbalanced plan that meets its hard constraints exactly, the bound is the
better of that value and zero.

The certificate sums with exact expansions of floating-point numbers,
keeps the rounding tails of products, and rounds every bound away from
the plan. What it cannot bound, it does not accept. So a true `optimal()`
does not depend on how the plan was computed, nor on the solver being
correct.

## The decision and the diagnostics

The certificate reports two kinds of numbers. Only the first kind enters
`optimal()`.

| Decision | Meaning |
| --- | --- |
| `strict_gap` | Gap between `primal` and the lower bound with no rounding allowance, plus `repair_cost` |
| `repair_cost` | Upper bound of the cost of restoring the hard constraints, infinite when a violation cannot be priced |
| `strict_cost_error` | Difference between `plan.cost` and `primal`, with no allowance |
| `marginal_error`, `local_marginal_error` | Violations of the hard constraints, relative to the side total and to each point's mass |

| Diagnostic | Meaning |
| --- | --- |
| `gap`, `transport_gap`, `source_gap`, `target_gap` | The same gap read above the rounding of the plan, and its three nonnegative parts |
| `cost_error` | `strict_cost_error` past the rounding of the plan |
| `dual_violation` | Largest pair violation, relative to the largest cost |
| `conditional` | The bound relied on the values and slopes of a custom divergence |
| `feasible_gap`, `marginal_cost_bound` | Balanced C++ `Certificate` only: the gap after repairing the potentials, and the cost of restoring the marginals |

The balanced C++ `Certificate`, returned by `certify` without `Options`,
has no strict fields. Its `optimal(tol)` requires `gap`, both marginal
errors, `dual_violation` and `feasible_gap + marginal_cost_bound` within
`tol`, and refuses a zero objective whose marginals cannot be restored at
zero cost. Python and the C++ overload with `Options` wrap it: there,
`strict_gap` is the larger of `gap` and `feasible_gap + marginal_cost_bound`,
and `repair_cost` is `marginal_cost_bound`.

The diagnostics forgive what the doubles of the plan cannot express:
sixteen units of the last digit of a double, times the masses of the plan
weighed by its costs, its potentials and the weights of smooth penalties.
They tell a plan that is optimal to the precision of its own numbers apart
from a plan that is wrong. Use them to understand a refusal, not to accept
a plan: a plan can show `gap == 0` and still be refused, because its
optimality rests on roundings that the tolerance cannot absorb.

## Expected refusals

The strict contract prefers a refusal to an unproven acceptance. The
following refusals are expected, even for plans that the solver computed
correctly.

| Situation | Why it is refused | What to read |
| --- | --- | --- |
| The optimum is nearly zero, as with points that coincide | A relative gap divides by nearly nothing, so any rounding is the whole gap. A plan of nearly zero cost passes only when its objective is exactly zero | `primal`, `gap` |
| A heavy fixed side whose marginals are rounded | Moving the missing mass back costs up to the diameter of the clouds plus the slope of the other side's penalty, per unit. With a target of `5e10` facing a source weight of `3e9`, one rounding already costs more than `1e-9` | `marginal_error`, `repair_cost` |
| Potentials far larger than the objective | The pair check rounds each price with a margin of a few units of the last digit of a long double, times the potentials: about `4e-18` of them in three dimensions. A capacity of `2^-32` at a distance of `2^16` gives potentials of `2^32` for an objective of 1, and a margin of `2e-8` | `gap`, the potentials of the plan |
| `all_pairs=False` | Without the pair check there is no lower bound, only the gap of the supplied potentials | `gap`, `marginal_error` |
| A violation that cannot be priced | Mass on a point that no plan may use, a negative flow, two fixed sides that both miss, an amount larger than a side's total, or a custom divergence whose slope cannot be evaluated where the repair needs it | `repair_cost` is infinite |
| Unresolved arithmetic | A stated cost that is NaN or infinite, an overflow, or a price that the verifier could only enclose in an interval, as with some small or fractional powers | `strict_gap` is infinite or larger than `gap` |

A refusal with a small `gap` and small marginal errors means: optimal to
the precision of the doubles, but not provably within `tol`. You can then
accept the plan on those diagnostics, check again with a looser `tol`, or
make the problem better conditioned: integer or dyadic masses, no single
mass many orders of magnitude above the others, weights of penalties of
the order of the costs.

## The pair check

`all_pairs` is true by default in C++ and in Python. The pair check is what
turns the potentials into a lower bound: it visits every pair of a source
and a target, and with the squared cost it skips groups of pairs on grids
and clouds using bounds on distances and potentials. In the worst case it
costs as many evaluations as there are pairs.

Turn it off only when that cost is out of reach. `optimal()` is then false
by design, and the plan has to be judged on `gap` and the marginal errors.
The solver's own status is separate from the certificate: a solve ends with
a pass over all the pairs that finds no arc of negative reduced cost, and
`status == optimal` reports that pass, whether or not you call `certify`.

## Known limits

- **The stated problem.** The certificate checks the masses and the
  amount you pass, as doubles. A cloud without masses is read as the
  solver of its problem reads it: the exact uniform probability `1/n` in
  balanced and partial transport and under the total variation, the
  double `1./n` at each point under the smooth penalties (KL, quadratic,
  your own divergence). Under the exact reading, a plan whose doubles
  miss `1/n` pays for it: shipping `0.2` to a point of capacity `1/5` is a
  violation, and an amount of 1 between thirds leaves a repair of 2^-54.
  An amount within the rounding of a sum of the explicit masses of the
  smaller side is that total exactly, as the solver reads it
  (`mass_sum_epsilon`): `m=sum(a)` is accepted even when the double sum
  rounds above the exact one. If the solver normalised your masses or
  adjusted the amount otherwise, the difference shows up as a marginal
  error or a repair cost, not as an acceptance.
- **Long double terms.** Sums are exact, but the terms of every penalty,
  a weight times an excess under the total variation as much as the
  functions of the smooth ones, are computed in long double. At `tol=0`,
  the verdict rests on that precision, some 19 digits: a cost off by
  2^-104 in 2 can read as exact. The final ratio to the objective is
  rounded up. A cost or a price below
  the range of long double, as a distance of 1/2 to the power 20000, reads
  as zero.
- **Custom divergences.** The verifier evaluates the function you supply.
  When a marginal falls between two doubles, it bounds the function above
  by its chord between them, and refuses when the function cannot be
  evaluated at either end of that chord: no value taken beside a wall or
  a pole stands for it. It brackets the dual from the values and
  slopes of the function, assumes the function convex and its slopes
  right, and sets `conditional`. Total variation,
  KL, quadratic penalties and unshifted KL mixtures have closed forms.
- **Geometric costs.** The independent `certify` functions take costs
  \(\lvert x - y \rvert^p\). For [symbolic](symbolic-costs.md),
  [dense](dense-costs.md) and [sparse](sparse-costs.md) costs, the
  solver's final pricing pass is the only check.
- **A relative tolerance.** `tol` is relative to the objective when it is
  positive. For an absolute bound, multiply `strict_gap` by `primal`.
