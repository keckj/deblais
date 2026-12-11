# Concepts

## The problem

Each source supplies mass \(a_i\), each target needs mass \(b_j\), and the
two totals agree. A route \((i,j)\) in the allowed set \(E\) costs \(C_{ij}\)
per unit shipped. Deblais computes shipped masses \(P_{ij}\) that minimize

\[
\min_{P\ge0} \sum_{(i,j)\in E} P_{ij}C_{ij}
\quad\text{subject to}\quad
\sum_j P_{ij}=a_i,\qquad \sum_i P_{ij}=b_j,\qquad P_{ij}=0\text{ outside }E.
\]

A [dense matrix](dense-costs.md) sets the price for every pair. A
[sparse matrix](sparse-costs.md) lists the allowed pairs and their prices.
A [symbolic formula](symbolic-costs.md) evaluates each pair from its coordinates.
For the geometric solver, all pairs are allowed and \(C_{ij}=|x_i-y_j|^p\).

With geometric costs and probability masses the optimal value is \(W_2^2\), the squared
Wasserstein-2 distance between the two measures, and \(W_p^p\) for another
exponent. Any \(p > 0\) is accepted (option `p`); the automatic mode is tuned
for \(p = 2\), see [Other costs](automatic-mode.md#other-costs).

Deblais solves this unregularized linear program and seeks an **optimal
vertex**. Check `plan.status` before interpreting the reported cost as the
minimum. A `stalled` plan can be suboptimal. For geometric costs the full
C++ certificate quantifies the marginal errors, dual violations and gap.
For the trade-off with entropic transport, see [deblais and remblais](remblais.md).

## The plan

An optimal vertex has at most \(n + m - 1\) non-zero entries, so the plan is
returned as a list of arcs `(source, target, mass)`, sorted by source then by
target. When \(n = m\) with uniform masses the plan is a permutation: the
optimal assignment.

## The potentials

The dual problem maximizes \(\sum_i a_i f_i + \sum_j b_j g_j\) over the
potentials that satisfy

\[
f_i + g_j \le C_{ij} \quad \text{for all } (i,j)\in E .
\]

At optimality the inequality holds for every
allowed pair, with equality on the arcs of the plan, and the dual value equals the
cost. The potentials are defined up to a constant (\(f + t\), \(g - t\)), and
PyTorch uses them as the mass gradients for balanced variations whose source
and target totals change by the same amount. This applies when the supplied
totals agree up to double-precision roundoff.

When the supplied totals differ within `mass_tolerance`, the solver transports
the target masses \(\tilde b = (A/B)b\), with \(A=\sum_i a_i\) and \(B=\sum_j b_j\).
The acceptance test is \(|A-B|\leq\texttt{mass_tolerance}\max(A,B)\).
A tolerance of zero requires equal totals, even when the difference is
smaller than one rounding unit of either total. An omitted mass array
represents a uniform probability measure of total mass one.
Autograd differentiates this normalization. Writing
\(\bar g=\sum_j (b_j/B)g_j\), the source gradient is \(f+\bar g\) and the target
gradient is \((A/B)(g-\bar g)\). Rescaling every target mass by the same
factor then has zero derivative, while rescaling all source masses changes
the transported mass and the objective proportionally.

In the geometric solver, points of zero mass take no part in the solve. Their potentials are completed
afterwards by a \(c\)-transform,
\(f_i = \min_j \bigl(|x_i - y_j|^p - g_j\bigr)\) (and symmetrically for \(g\)),
so that the pair stays feasible on all the points. When the points of each
side fill a regular or rectilinear grid (an image, a volume) and the cost is
the squared distance, this transform is separable: it is computed one axis
after the other by lower envelopes of parabolas, in time linear in the
number of cells instead of \(n\,m\). A full \(512 \times 512\) image with
its empty pixels then costs the same as its non zero pixels alone.

## Certificates

A plan with the right marginals and a feasible pair of potentials with the
same value prove each other optimal: this is linear programming duality, and
it does not depend on how they were computed. For geometric costs, `deblais::certify` (C++)
reports the following floating-point diagnostics.

| Field | Meaning |
| --- | --- |
| `marginal_error` | largest error on a row or column sum, relative to the total mass |
| `local_marginal_error` | largest row or column error relative to that site's requested mass, infinite for a nonzero residual at a zero-mass site |
| `gap` | \(\lvert \text{primal} - \text{dual} \rvert / \text{primal}\) |
| `dual_violation` | largest \(f_i + g_j - \lvert x_i - y_j \rvert^p\), relative to the largest cost |
| `feasible_gap` | gap to the dual after subtracting each row's largest positive violation from its source potential, relative to the primal objective |
| `marginal_cost_bound` | upper bound on the extra cost of restoring the requested marginals, in the same units as `feasible_gap` |

For a plan with exact marginals, the adjusted dual is a lower bound in exact
arithmetic. Thus `feasible_gap` measures possible excess cost on the scale of
the plan itself, even when a distant pair makes the largest arc cost enormous.
When marginals are approximate, restoring them can change the cost. For
example, moving a missing mass of \(2^{-54}\) across an arc priced at
\(2^{54}\) costs one unit, even if the submitted plan has zero cost and
each marginal error is below \(10^{-15}\). The full check requires
`feasible_gap + marginal_cost_bound <= tol`. It bounds the mass to be
reassigned using row deficits and column surpluses. On a forest it can
tighten the bound by solving for feasible flows on the existing arcs.
A zero-cost plan passes the full check only when its marginals can be
restored at zero extra cost.

The objective diagnostics use absolute units for a zero primal objective. The verifier
retains the rounding tails of sums and products before
subtracting the objectives. For squared distance this includes the rounding
tails of coordinate differences and squares. For Euclidean distance it refines the
norm using the residual of its square. For other powers it encloses ambiguous
costs with bounds on roots and products. Any unresolved width on shipped arcs
enters the reported gaps, and row repairs use lower cost bounds, so an uncertain
cost can give a conservative gap. On platforms with binary64 `long double`,
the solver refines the weighted objective when distances close to one place
that objective near a rounding boundary.
If 1,024 refinements still leave two adjacent values for the displayed
objective, the solver uses the one with an even significand. The certificate
checks the cost bounds independently.

At very small positive powers, most nonzero distances have prices close
to one. The solver and verifier sum the shipped masses and their price
corrections separately to retain differences that would disappear when
rounding each price. If a binary64 rounding boundary is still ambiguous
after 6,144 bits of refinement, they round the final objective estimate.

A plan supplied to `certify` can contain a negative shipment. The
verifier rejects such a plan and still tries to report its signed primal
value. If cancellation prevents it from determining that value at its
precision limit, the diagnostic is `NaN`.

Both the total-mass and local marginal errors enter `optimal(tol)`.
For example, with three equally
weighted sources and one target, each exact shipment is \(1/3\). Three
copies of the nearest double sum to \(1-2^{-54}\). The verifier reports
the residual \(2^{-54}\), which passes the default marginal tolerance
and fails a tolerance of zero.

The full check covers all point pairs. On grids with the squared cost,
it skips groups of target cells using bounds on their distances and
potentials. In the worst case it visits every pair. The solver itself ends with a pass over all the
pairs (with pruning) that finds no arc of negative reduced cost; that is what
`status == optimal` reports.

## Integer and real flows

For the geometric solver with balanced integer masses within the supported range, automatic mode
returns flows in exact integer units. Many partial sums of integer masses
coincide, so the simplex can spend pivots moving zero mass. For nonuniform
integer masses it breaks these ties by adding a deterministic perturbation
totalling 0.4 flow units on each side, then solves with double arithmetic.

On the resulting forest, each leaf has just one possible flow, its remaining
mass. Removing leaves in turn recovers the flows for the original marginals
using integer arithmetic. The costs are unchanged by the perturbation, so the
dual potentials still certify the recovered plan. If the perturbed solve
fails to reach optimality or the forest cannot carry the original masses,
deblais retries with the integer simplex.

Assignments and the closed-form solver on the line use integer arithmetic
directly when eligible. With uniform masses the returned masses are multiples
of the common flow unit. Set the option `flows="integer"` to force integer
arithmetic throughout, or `flows="real"` for double arithmetic on the
original masses.

Uniform masses on clouds of different sizes could take integer flows too
(\(m / g\) per source and \(n / g\) per target, \(g\) their gcd), but most pivots
are then degenerate: from 200 000 to 800 000 points, real flows are 1.3 to 2.6
times faster, so the automatic mode chooses them.

The simplex prices arcs in double precision. Check `plan.status` before using
its objective as an optimum. A `stalled` result supplies a feasible plan whose
optimality the solver could not confirm at the available precision. This can
occur when distinct transport costs span many orders of magnitude.

## The methods

### `line`: closed form in dimension 1

On the line the optimal plan is the monotone rearrangement: sort both clouds
and merge. \(O((n + m) \log (n + m))\), a hundred million points in seconds.

### `simplex`: network simplex with column generation

The transport problem is a minimum cost flow on the complete bipartite graph,
which has \(n\,m\) arcs. A classical network simplex stores all of them. Here
the cost is geometric, so the arcs are never stored:

- a **pricing pass** looks at all the pairs for the current potentials and
  keeps, for each source, the few arcs with the most negative reduced cost. It
  runs in parallel, filters in single precision before confirming in double,
  and prunes whole blocks of targets with bounding boxes;
- the **simplex** then pivots on this small pool of arcs only, with a strongly
  feasible spanning tree;
- when the pool is optimal, a new pass is made. The solve ends when a pass
  finds nothing.

Memory is linear in \(n + m\). On large problems, helper threads keep pricing
ahead of the simplex while it pivots.

### `multiscale`: a warm start from coarse problems

The points are sorted along a Hilbert curve and clustered. The coarse problem
between clusters is solved first; its plan and potentials are refined into a
start for the next level, down to the full problem. The final simplex then
starts close to the optimum.

### `decomposition`: parallel sweeps of a domain decomposition

At each level of the multiscale start, the sources are split into cells. The
cells of a partition are independent sub-problems, each between its sources
and the targets they currently ship to: they are solved in parallel, and
staggered partitions let mass cross the cell boundaries. A few sweeps bring
the plan close to the optimum; the global simplex only has to finish the
job, with a number of pivots that is a small fraction of the number of points.

For assignment problems (as many targets as sources, uniform masses) the
levels are solved by an auction algorithm rather than by the simplex, which
is much faster on them; the final simplex starts from the plan of the auction
and proves optimality.

The auction lowers its step \(\varepsilon\) in stages, and on uniform clouds a
stage costs at most about a hundred bids per point. On clouds with empty
regions, such as letters or the tails of a Gaussian, a stage can start a
price war: the prices climb by steps of \(\varepsilon\) until a point decides
to cross the gap, thousands of bids per point. deblais caps every stage at
128 bids per point. When a stage runs out, the auction gives up and the
simplex solves that problem. A few price wars early on are common and do not
say much about the rest of the solve: the auction is turned off for the rest
of the solve only once three auctions failed and the failures exceed 5 % of
the auctions started (counted as 400 at least).

The direction matters too. When one cloud is concentrated and the other
spread out, an auction whose bidders are the spread-out points converges much
faster. On assignment problems in dimension 2 and above, deblais compares the
mean spacing between neighbouring points of the two clouds and, when the
sources are clearly closer to each other than the targets (ratio below 0.8),
solves the transposed problem and swaps the plan back (`Stats::swapped`). The
result is the same plan; `Options::orientation` forces either direction.

Swapping does not always suffice: a Gaussian against a uniform square still
starts price wars, the sources of the center outbidding each other for the
few targets near them. With `reverse_bids`, the targets bid for the sources
too, alternating with the forward bids (the forward / reverse auction of
Bertsekas and Castañon): 48 forward bids per source, then stages of 4, both
sides keeping the same \(\varepsilon\)-complementary slackness. In the plane, a
million points go from 300 s to 20 s. On clouds in clusters the reverse bids
are as expensive as the forward ones and make the failing auctions last
longer, so the option is off by default and `tune` tries it.

This is the method that benefits the most from several threads (see
[Performance](performance.md) for the measured scaling), and the default
above a few thousand points.
