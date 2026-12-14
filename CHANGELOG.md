# Changelog

All notable changes to deblais. Versions follow
[semantic versioning](https://semver.org/): a major version may break existing
code, a minor version only adds features. Each section below is also the text
of the corresponding [GitHub release](https://github.com/keckj/deblais/releases).

## 2.3.0 (2026-12-14)

### Added

- An independent certificate for partial and unbalanced plans:
  `deblais.certify(plan, x, y, a, b, mass=...)` and
  `deblais.unbalanced.certify(plan, x, y, a, b, penalty)`, and in C++
  `deblais::certify<D>(source, target, plan, options)`, which returns a
  `PenaltyCertificate`. From the plan and the problem alone, the potentials
  are made feasible on every pair, and the gap between the objective of
  the plan and their dual value bounds its distance to the optimum, as a
  sum of nonnegative terms per arc and per point. The total variation,
  Kullback-Leibler and quadratic penalties, and the Kullback-Leibler
  mixtures without shift, are certified from their closed forms; a shifted
  mixture, any other law and a divergence of your own are read through
  their function, and the certificate says so (`conditional`).
- `PenaltyFunction::total_variation()`, `kullback_leibler()` and
  `quadratic()` in C++: the divergences of the library as functions, to
  pair one of them with a divergence of your own on the other side.
- A documentation page, About the certificate: what `optimal()` promises,
  the refusals to expect, the diagnostics and the known limits.

### Changed

- `PenaltyCertificate::optimal()` and `Certificate.optimal` decide on the
  new `strict_gap`: the gap between the objective of the plan and its dual
  bound with no allowance for rounding, plus `repair_cost`, an upper bound
  of the cost of restoring the fixed marginals, the capacities and the
  transported mass that the plan misses by roundings. The rounding
  allowance of `gap` and `cost_error` made them accept a plan up to a few
  units of the last digit of its masses times its costs and weights, and
  four constructions turned that allowance into false optima (a potential
  of 2^50 cancelling against its pair, a transported mass short by 2^-32
  at zero potential, carries lost on masses of 2^-140, sums regrouped).
  `gap` and `cost_error` remain, as diagnostics; `strict_cost_error`
  compares `plan.cost` with the primal with no allowance. A refusal is
  now the answer wherever the tolerance cannot absorb the rounding: a
  plan whose optimum is nearly zero (points that coincide under a smooth
  divergence), or a heavy fixed marginal rounded far from its sources
  under a heavy penalty. A violation that cannot be priced (mass on an
  excluded point, two fixed sides that both miss, a slope of a custom
  divergence that cannot be evaluated, an amount below zero or above a
  total) makes `repair_cost` infinite; an amount within the rounding of
  the smaller total is that total, as the solver reads it
  (`mass_sum_epsilon`), so `m=sum(a)` stays certified when its double sum
  rounds up. Equal totals snap on either side that has masses, so
  `Orientation::swapped` reads the same amount as the default orientation
  instead of refusing it. A cloud without masses is read as its solver reads it:
  exactly `1/n` in partial transport and under the total variation, with
  the exact sign of each excess rounded away from zero and a total of
  exactly 1, and the double
  `1./n` under the smooth penalties. The sums of the certificate
  are now exact expansions; a divergence of your own is bounded by its
  chord between the doubles around a marginal, and refused when the
  function cannot be evaluated at either end of it; the strict values
  round up to doubles, so a bound of `exp(-1000)` is not a zero, and so
  do the marginal errors. Potentials
  far larger than the objective, as `2^32` for an objective of 1, are
  refused by the rounding of the pair check. See About the certificate.
- The balanced `Certificate::optimal()` is false without the pair check
  (`all_pairs=false`), as the other certificates already were: that check
  measures no dual. Its marginal errors and its gap remain as diagnostics.

### Removed

- A divergence of your own given as Python functions compiled by Numba.
  A Symox expression of `deblais.penalty_symbols()` does the same with
  no derivative to write, and runs as native code; C++ lambda strings
  remain for the rest. A Python function now raises a `ValueError`
  that names both forms.

### Fixed

- When every point is in one place, no pair costs anything and the
  tolerances of the smooth penalties now come from the penalties (their
  weight, times the mass under the quadratic one) instead of a scale of 1.
  Under a weight of 1e-9 a solve from a plan stopped on a pair violated by
  0.8 % of the potentials, at a cost 1.5e-5 above the solve alone, which
  `certify` refused (found by the fuzz).
- A balanced cloud of real masses with a very light point no longer returns
  a plan that is off by 0.07 % and that `certify` refuses: the simplex may
  end with such a point hanging from its root by a flow below its rounding,
  so it carried no route, and the plan was rebuilt without it (113,197
  sources against 19,036 targets in two dimensions, cost 1.79251 instead of
  1.79121). The point now joins the plan by its cheapest arc, with the
  potential that makes this arc tight.
- Under a divergence of your own, a point without mass, which may receive
  some when D(r|0) is finite, is solved from the slope just above
  zero: a total variation given as a function cost 3.79 instead of 1.85 on
  a cloud with points without mass. Under a squared Hellinger distance, a
  side without mass now receives some instead of none, at a lower cost.
  A step along which the dual is flat to its rounding is now taken whole:
  such a solve stopped there with status 1 and infinite flows, its nodes on
  a line left just past it.
- With one side fixed under the quadratic or Kullback-Leibler penalty, the
  fixed side receives its masses to 1e-9 of each: heavy points that ship
  little to a light fixed side left the rounding of their masses on it, and
  `certify` refused the plan (`local_marginal_error` 1e-4 to 1e-3, sources of
  masses up to 1e9 against a total of 1 on the targets). The rounding is now
  shared between the points that are not fixed.
- A solve from a plan (`start_source`, `start_target`) under an unbalanced
  penalty no longer keeps a negative flow next to a much heavier point: the
  repair of the forest of the plan allowed each flow the rounding of the
  heaviest mass of the problem, and a light fixed target beside a point of
  mass a million went without up to 0.2 % of its mass (8 draws in 12 refused
  by `certify`). Each flow is now allowed the rounding of its own subtree.
- Partial transport (`transported_mass`) from heavy points no longer returns
  `stalled` on an optimal plan: an unsaturated source of mass 1e5 keeps a
  potential of rounding, 1e-19, and the check of the solver allowed the gap
  the rounding of the objective only (3 lognormal draws in 30 stalled). It now
  also allows the rounding of the reservoir potentials on each mass.
- A transported mass set to the smaller marginal total summed in a loop
  (`std::accumulate`) is no longer refused as exceeding it: such a sum is off
  by up to one rounding per mass, 72 on 180,000 masses, and only the
  rounding of a pairwise sum was allowed (4 log2 n). The allowance is now the
  larger of the two.
- Under a divergence of your own, a node sent below the potential where its
  divergence becomes a line without end (a total variation that receives more
  than its mass) is held there, up to the whole mass of the problem, instead
  of being given an infinite mass; and a point without mass at the potential
  where it holds nothing keeps its potential free instead of being lent a
  mass below zero. With the entry above, a total variation against a
  Kullback-Leibler divergence, both given as functions, on clouds with points
  without mass, now ends at its optimum: 2.2.0 returned a plan 0.5 % above it
  with status 0 on one such cloud, and stopped after 200 rounds on another.
- Balanced plans keep the mass of every point to 1e-9 of it: a light point
  among heavy ones could be left with flows that missed its mass by a few
  units of the last digit of the total, and `certify` refused the plan
  (`local_marginal_error` above 1e-9) on about 4 in 1,000 random clouds
  with masses spread over many orders. The flows of such a plan are solved
  again on its forest; the cost and the time are the same.
- Under the total variation, clouds whose costs tie on a lattice no longer
  end with `stalled` on an optimal plan (14 draws in 31,000 of the fuzzing,
  from 31 to 114,000 points). The ties were broken by the rounding of the
  lowered costs, and left a plan that only the exact prices refuted, by
  less than a unit of their rounding. The second simplex ran on the exact
  reduced costs only when the rounded ones had no slack at all; it now does
  whenever that slack is below 2^-40 of the size of the potentials.
- `KLMixture(..., shift=...)` lets a point without mass receive some, as its
  divergence asks: its law was not a number at a = 0, which kept such points
  out of the problem. Near q = 0 its marginal is now read with `expm1`, and
  keeps its digits down to the lightest masses.
- A balanced cloud of real masses in two or three dimensions no longer
  returns a plan with status `stalled` and a cost above the optimum (27,885
  points on each side, light points of 1e-6 among heavy ones: cost 3.0954921
  instead of 3.0954920). The flows of the optimal forest, solved again
  exactly on the original masses, could come out at -5e-18 on its
  degenerate arcs, which made the forest look infeasible, and the plan
  was rebuilt from a coarse start. Such flows, together within a few
  roundings of the total and a billionth of the mass of each point they
  touch, are now read as zero, if mending the masses they leave costs no
  more than the simplex allows its plans. The solve also takes half the
  time (8.4 s instead of 19.9 s).
- With one side fixed under a divergence of your own, the fixed side keeps
  its masses to 1e-9 of each: the forest that the simplex leaves near the
  optimum may hold an arc that ships backwards, by a few digits of the
  masses, and the plan left it out (a target of mass 6.14 under 750 sources
  missed 1.8e-9 of its mass, and `certify` refused the plan). The arcs of
  each fixed point are now scaled to its mass when they miss it by a few
  digits; a fixed point of positive mass that the plan leaves without any
  arc now makes it `stalled` instead of `optimal`.
- `certify` no longer refuses an optimal plan of cost zero under a divergence
  of your own that it reads through its function (points that all coincide,
  under a Kullback-Leibler mixture with a shift: a gap of 2.4e-15 against an
  optimum of 1e-29). Such a function gives its values in doubles, each
  rounded to a unit of the weight times the mass: these units are now
  allowed in the gap of the side that the divergence prices, never on the
  arcs nor in the cost, where a heavy weight would hide a plan off its
  optimum.
- Under the Kullback-Leibler penalty, points on a line under a light
  penalty no longer end with `stalled` after 5,000 passes stuck at the same
  violation (0.46 against a tolerance of 8e-12): exponentials that far
  apart no longer move under the pivots. Such a solve now starts again on
  the path of the divergences given by their function, and ends at its
  optimum (two draws of the fuzzing).
- Under the quadratic penalty with a fixed side, a solve no longer ends
  without shipping anything to a heavy fixed point (a target of mass
  91,074 among 20,081): the repair of the forest cut every arc around it,
  whose flows asked for negative masses, and a fixed point alone holds its
  mass at every potential, so no arc to it ever looked worth entering. A
  fixed point now keeps its last arc, as a point under a wall does; a
  start from a plan or from potentials hangs its lone fixed points on
  their closest point by a tight arc; and a fixed point of positive mass
  left without any arc makes the plan `stalled`.
- On a line under a power of at least 1, a network simplex asked for by
  `method` no longer ends with `stalled` on an optimal plan whose last
  violations sit at the rounding of its potentials (115,134 points under
  `p = 3`: the optimal cost, and violations of 3.8e-17 that no pivot could
  take). Such a solve now takes the sorted coupling, optimal on a line,
  with its own dual, and keeps the simplex when that dual does not check.
- With a fixed side, a light fixed point no longer receives the rounding of
  a heavy tree (a target of 7.2e-7 at the top of a tree that shipped 3.4e7,
  under a Kullback-Leibler divergence of weight 0.00126 on the sources: 0.45 %
  over its mass). The sums over the trees now carry their rounding, each
  tree is read from its heaviest point whose penalty takes a change of
  mass, and a tree out of balance is settled from its own signed sum. A
  fixed point that still misses its mass by more than a millionth makes
  the plan `stalled`.
- `certify` reads the objective of a mixture of Kullback-Leibler
  divergences more tightly near its balance (3,805 and 1,324 points that
  coincide, of cost 2.3e-28, gave a relative gap of 0.0235). A point now
  splits its mass between the terms of the mixture as the least divergence
  does to the second order, where the split in proportion to the masses
  overstated the gap by 4.3 % here. Both values still come from the same
  split, so the primal remains an upper bound. Such a plan, whose optimum
  is nothing but rounding, is still refused by `optimal()` (see Changed).
- A divergence given by its law (`ExpSumDivergence`, `KLMixture`) no longer
  returns a wrong value near the wall of a shifted law. The search for the
  price of a marginal could bounce between the two ends of its bracket
  without leaving it, and gave up after 400 rounds on a price far from the
  root (0.259 instead of 0.736, a value 0.0386 too low). Out of a million
  draws, 33 to 45 failed this way, the plain shifted Kullback-Leibler
  divergence included. A solve under such a law could return a plan that
  `certify` accepted with a negative gap: its cost was 0.106 below the dual
  bound. A Newton step that is not half the one before the last now gives way
  to bisection, and every draw finds its price to the rounding. After 300
  rounds the search bisects alone, in the order of the doubles, so that any
  bracket closes within 64 more; a slope that underflows between two finite
  ends no longer stops it; a search that still fails returns NaN rather than
  a price that is not the one of the marginal.
- `PenaltyCertificate::optimal()` and `Certificate.optimal` now refuse a
  negative gap beyond the tolerance, in total and on each side: a plan
  below its own dual bound means that the primal or the dual is wrong,
  never that it is optimal.
- `certify` no longer reports a gap made of potentials that are only
  roundings. Under the penalties of the library no plan costs less than
  nothing, so the potentials zero are a dual of every plan, and the
  certificate now takes the better of the two. 1224 sources and 238 targets
  at one point under the quadratic had potentials of 2e-21, read from
  marginals off their masses by less than their last digit: a gap of
  2.6e-22 on an optimum of 7e-35. That dual is used only for a plan that
  meets its fixed marginals, capacities and transported mass exactly. A
  divergence of the user's keeps the potentials of the plan alone. A plan
  of cost exactly zero is then certified; one of cost 7e-35 is still
  refused by `optimal()`, whose strict gap is its whole objective.
- `certify` no longer lets the weight of a total variation hide a cost of
  transport. A marginal off its mass by a unit of its last digit costs the
  weight times that unit, an allowance now given to the gap of its side
  only, where it was taken from the whole gap: two crossed points under a
  total variation of weight 2^50 cost 10 against an optimum of 2, and were
  certified. A cost NaN is now refused.
- `certify` no longer refuses an optimal partial plan for the rounding of a
  potential below zero on a heavy point. A potential of -2^-58, left by
  potentials of 0.03, weighs the mass of its point: 3.5e-12 on a source of
  1e6, a gap of 2.3e-9 on a plan of 1.5e-3. Under a capacity such a residue
  is now raised to zero before the potentials are repaired, which keeps the
  dual a bound.

## 2.2.0 (2026-12-12)

### Added

- Divergences given by their law, a sum of exponentials times polynomials:
  `deblais.KLMixture(weight, shares, rates, shift)`, a mixture of
  Kullback-Leibler divergences of different stiffness, shifted or not, and
  `deblais.ExpSumDivergence(law, weight, offset=...)`, any law of up to 8
  rates. The simplex follows the law in one pass and the function that the
  law gives certifies the plan: exact, with no compiler, on clouds, grids,
  cost matrices and costs of your own, with the gradients of the masses and
  of the weights. In C++, `deblais::ExpSumDivergence` and its `function()`.
- A plan to start from, for every unbalanced penalty but the total
  variation: `deblais.unbalanced.solve(..., start=plan)`, and `solve_grid`
  and `solve_matrix`. The forest simplex starts from the forest of the
  arcs of a plan of a near problem, and the returned plan is the same
  exact one. On 50,000 points per side in the plane, masses that move by 1%
  are solved 4 to 9 times faster, a weight changed by 1% 3 to 6 times
  faster. Under `KL` the solver drops a plan whose mended forest is far
  from its own coarse prediction, and solves as alone: a weight changed by
  a fifth or more then costs about 5% more than alone, instead of up to
  three times more. In C++, `Options::start_source` and
  `Options::start_target`.

### Changed

- The potentials of the points without mass of two clouds come from a
  search by boxes instead of a pass over every pair, with the same values.
  With 30,000 points per side in the plane, a solve whose points are 90%
  without mass takes 0.10 s instead of 0.84 s.
- The automatic method reads the intrinsic dimension of the clouds (a
  Levina-Bickel estimate on 2,048 points). Clouds spread out in a high
  dimension (a Gaussian from dimension 6, a uniform cube from dimension 7),
  cost `|x - y|^2`, up to 100,000 points (16,000 for an assignment), go to
  the plain simplex instead of the decomposition: 1.4 to 2.8 times faster
  from dimension 8 to 32, 1.15 to 1.9 times for a Gaussian in dimension 6.
  Clouds that lie near a surface keep the decomposition, which wins there.
- In C++, from dimension 20 a row of costs `|x - y|^p` is summed one axis
  at a time over a block of targets, in the pricing of the simplex and in
  the auction: 1.6 to 2 times faster in dimensions 24 to 128, with the
  same plans. Each cost of a row now equals the cost of the same pair
  bit for bit, whatever the compiler fuses.
- On a cost matrix, masses that span hundreds of orders of magnitude are
  solved 2.6 times faster again, with the same pivots: the exact flows add
  their sums by one linear merge and compare two of them without forming
  their difference. On five pairs of Gaussian masses of 500 points, 9 s
  instead of 24 s.
- In Python, the default cost `|x - y|^2` above `deblais.max_dim` is
  priced by boxes of targets, and guided by the plan of coarse clusters
  where they are small next to the moves of the mass once the barycenters
  meet. Two samples of a surface, 20,000 points: 3.4 s instead of 319 s in
  dimension 9, 6.0 s instead of 572 s in dimension 16; one cube sampled
  twice in dimension 9, 4.6 s instead of 6.9 s; other spread out clouds in
  the same time. A formula of your own that grows with the gaps takes the
  same test of the guide: a cube and its shift in dimension 9 are solved
  1.7 times faster.
- In C++, `deblais::certify` of a plan between two clouds under `|x - y|^2`
  bounds the dual constraints by blocks of targets, as on a grid, and finds
  the largest cost by a search that skips the boxes no farther than the
  farthest target found: 2.2 to 4.6 times faster on 20,000 sources and
  40,000 targets in dimensions 2 and 3, with every field equal bit for bit.

## 2.1.0 (2026-12-12)

Version 2.1.0 makes a cost of your own, written as a formula, as fast and
as frugal as the built-in ones where its shape allows: every transport takes
it, balanced, partial and unbalanced under every penalty, and a formula that
grows with the gaps between the points is solved without a cost matrix, in
memory linear in the points, with the same exact plans and certificates.
The interface of 2.0.0 is unchanged.

### Added

- A cost of your own takes every penalty of unbalanced transport:
  `deblais.unbalanced.solve(x, y, a, b, deblais.KL(weight), cost=...)`, with
  `KL`, `L2`, a `Divergence` or one penalty a side, as do the clouds above
  `deblais.max_dim` dimensions. In C++, `solveCost` reads
  `MatrixOptions::penalty` and `penalty_function`. The solver of these
  penalties computes the costs of every pair again, row by row, at each of
  its full pricing passes, a few to a few tens per solve, and stores no
  matrix. The PyTorch gradients are those of the
  other costs.
- A symbolic cost that grows with each |x_k - y_k|, such as a Manhattan,
  Minkowski or truncated distance or log(1 + |x - y|²), is priced and
  certified by boxes of targets in every solve, balanced, partial and
  unbalanced under every penalty, as the costs |x - y|^p of two clouds are,
  in place of every pair at each full pricing pass. No cost is stored: the
  memory stays linear in the number of points. deblais proves the property
  from the formula. `deblais.analyze_cost(cost, dim)` reports what it proves
  and where the proof stops. In C++, `solveSymbolic` takes a compiled kernel
  and the claim (`SymbolicCost::monotone`).
- A symbolic cost that is exactly |S (x - y)|^p, S diagonal, such as the
  squared distance written as a formula or sqrt(t0² + 4 t1²), starts from
  the plan of the clouds S x and S y, as two clouds do, then prices and
  certifies the formula itself. Balanced, 20 000 uniform points a side in
  the plane: 141 s to 0.43 s for the squared distance (0.27 s as two
  clouds); partial, 1.1 s (0.6 s); under `TV`, 2.9 s (1.5 s). Unbalanced,
  30 000 points a side under `KL(0.3)`: 34 s to 1.7 s for the squared
  distance and 14 s to 5.6 s for the elliptic one. `deblais.analyze_cost`
  reports the form (`native`); in C++, `SymbolicCost::power` and `scale`
  state it.
- Any other symbolic cost that grows with each |x_k - y_k|, such as a
  Manhattan distance or log(1 + |x - y|²), starts its balanced, partial and
  `TV` solves past 1 024 points a side from its own coarse problems: the
  plan of the same formula between groups of four neighbouring points,
  solved the same way, then spread over the pairs of each group. The plan
  stays exact and the memory linear. 20 000 uniform points a side in the
  plane, the targets shifted by 0.3, 4 threads, log(1 + 10 |x - y|²): 122 s
  to 4.8 s balanced, 10.8 s to 2.0 s partial, 7.1 s to 1.7 s under `TV`. A
  Manhattan distance: 114 s to 88 s balanced, where most plans tie and the
  rounded costs break the tie in their last bit, as with a dense matrix of
  the same costs; 33 s to 3.8 s partial, 10 s to 3.8 s under `TV`.
- Two tables, in the README, the getting started page and the page of
  custom costs, show what each input supports in balanced, partial and
  unbalanced transport, by which method, and whether it is built in or
  compiled at first use; and which formulas are solved faster.
  `tools/support_tables.py` draws them.
- Two more tables open the page of unbalanced transport: which solver takes
  each pair of source and target penalties, and what each solver supports,
  from the inputs to integer flows, assignments, tuning and PyTorch
  gradients.
- PyTorch gradients of the masses and the weights for every penalty:
  `plan.cost` of unbalanced transport is differentiable with respect to the
  masses and the weights under a `Divergence` and when the two sides pay
  different penalties, as it already was with respect to the positions and
  the costs. The gradient of a mass a is the weight times the derivative of
  D(r | a) in a, at the mass r that the plan ships; that of a weight is the
  divergence of its side. A symbolic divergence is differentiated in a
  symbolically; a C++ lambda or a Python function gives the derivative as
  `Divergence(..., grad_a=...)`.
- A sixth interactive demo, [a site in relief](https://keckj.github.io/deblais/earthworks-3d/):
  the cut and fill example in 3D, with its arcs of haul, its spoil and
  borrow heaps, and the plans of 25 limits.
- symox joins the related projects of the README, and the interactive
  unbalanced example of the README is now the tracking of particles.

### Changed

- A penalty of your own, `deblais.Divergence` in Python and
  `Penalty::custom` with `Options::penalty_function` in C++, is no longer
  experimental: its interface is stable from 2.1.0 on, and the warnings
  are gone from the documentation.
- The README and the documentation say which method solves what: the network
  simplex for balanced, partial and total-variation transport, the forest
  simplex of Agazzotti, Chambolle and Royer (arXiv:2610.13847) for the other
  penalties, now cited in the references. The pages are revised throughout,
  and the README gives its timings on 8 cores and as figures.

### Fixed

- The exact certificate of a plan from a cost without a matrix (a formula,
  a callable) kept the arcs nearly tight between parts of the plan, which a
  cost tight along whole lines, as a Manhattan distance between equal masses,
  holds on most pairs: 1.6 GB of memory for 5 000 points a side, and an
  exhausted memory at 20 000. It now keeps a number of them linear in the
  points, then goes on without them: 45 MB, and 131 MB at 20 000. It also
  rules out a plan that can still improve in a few passes over the points
  instead of eight.
- Total variation with a penalty per side lowers the costs of the dearer
  side by an offset, rounded down. Two costs that differ by less than their
  last bit could then fall on one lowered value, and a plan worse by that
  difference be proved optimal. The certificate now adds each cost and its
  offset exactly, and when it rules out the plan, a second pass prices the
  arcs whose cost was rounded by their exact reduced cost and finishes the
  plan: the plan is then optimal, or reported `stalled` in the rare cases
  where that pass cannot improve it. The difference of the two penalties
  was also rounded to nearest, so that a unit the dearer side lacks could
  pay its penalty when creating it on the other side and sending it cost
  less by the last bit. The difference is now rounded down, and that
  choice is made exactly.
- A formula proven to grow with the gaps no longer rejects valid clouds
  from the range of its costs. The range came from the corners of the box
  of both clouds, which no pair need reach, and a negative cost there
  stopped unbalanced transport. It now comes from the widest and narrowest
  gaps between the two clouds, and from the pairs when those still fail.
- The parallel start of the simplex from a forest of a million nodes or
  more wrote the first entry of each piece of its tour twice, in a race
  with the thread that read it.

## 2.0.0 (2026-12-11)

Version 2.0.0 gives the Python functions a new interface, which separates
what the problem is from how it is solved, and adds to unbalanced transport
the Kullback-Leibler and quadratic penalties, a penalty for each side and a
penalty of your own. The plans stay exact: sparse, with their dual
certificate, and without entropic regularization. The C++ interface keeps
its names.

### Breaking changes

The Python functions took some thirty keywords, where the kind of problem
(`m`, `unbalanced`, `unbalanced_type`) sat among the settings of the
solver. Version 2 has three ways to state a problem and one object for the
settings:

- **Balanced and partial transport** are `deblais.solve`, `solve_grid`,
  `solve_matrix`, `wasserstein2` and `tune`. The prescribed mass of a
  partial plan is `mass=`, formerly `m=`.
- **Unbalanced transport has its own module**, `deblais.unbalanced`, with
  `solve`, `solve_grid`, `solve_matrix` and `tune`. The penalty comes after
  the masses and is an object that holds its weight: `deblais.TV(weight)`,
  the total variation of version 1, and the penalties that this version
  adds, listed below.
- **The settings of the solver are one object**, `deblais.Options`, passed
  as `options=`: threads, method, flows, potentials and the settings of each
  method. It is immutable, prints the fields that differ from the defaults,
  and `replace` returns a changed copy. A dictionary of its fields is
  accepted in its place.
- **`tune` returns a `deblais.Tuning`**, with `options`, `seconds`,
  `seconds_automatic`, `trials` and `plan`, and `recipe` returns the
  `Options` of the automatic mode. Both go back to a solve as `options=`.
- **A cost of your own is `cost=` of `deblais.solve`**, which replaces
  `solve_jit`. Above `deblais.max_dim` dimensions the squared distance is
  compiled on first use by the same call.
- **Formulas are read from Symox alone.** The SymPy backend of the costs is
  removed: a formula is a Symox expression, of Symox 0.1.2 or later. Code
  that passed SymPy expressions since 1.2.1 has to build them with Symox.
  `examples/jit_sympy.py` and `examples/jit_symox.py` become
  `examples/jit_anisotropic.py` and `examples/jit_quartic.py`.

| Version 1 | Version 2 |
|---|---|
| `solve(x, y, a, b, m=0.5)` | `solve(x, y, a, b, mass=0.5)` |
| `solve(x, y, a, b, unbalanced=0.1)` | `unbalanced.solve(x, y, a, b, TV(0.1))` |
| `solve(..., threads=8, method="simplex")` | `solve(..., options=Options(threads=8, method="simplex"))` |
| `solve_jit(x, y, cost=c)` | `solve(x, y, cost=c)` |
| `tune(x, y)["options"]` | `tune(x, y).options` |
| `recipe(2, n, n)["method"]` | `recipe(2, n, n).method` |

A call written for version 1 raises a `TypeError` that names the argument
and gives the new spelling. See the
[Python reference](https://keckj.github.io/deblais/python/#coming-from-version-1).

### Added

- **Unbalanced transport with Kullback-Leibler and quadratic penalties.**
  `deblais.KL(weight)` and `deblais.L2(weight)` in Python, `Options::penalty`
  in C++, replace the total variation of each marginal by
  `weight * KL(r | a)` or `weight / 2 * |r - a|^2`. Under the first every
  mass is multiplied by a factor and never vanishes, a growth or a decay;
  under the second it moves in proportion to its price and can reach zero,
  a supply or a demand curve. Both are solved exactly, without entropic
  regularization, by a simplex on forests: the plan is sparse, its
  potentials are the dual solution, and every pair is checked against them.
  `plan.cost` is differentiable with respect to the positions, the masses
  and the penalties. Any dimension and any exponent `p`; fastest for `p=2`
  in dimension 1 to 3. A very light Kullback-Leibler penalty, under which
  the simplex on forests loses precision, is solved as a penalty of your
  own: the same optimum, checked by its marginals and its potentials. In
  the plane, eight threads, clouds 0.05 apart, three draws: 3.3 to 3.5 s at
  100,000 points a side, 7.7 to 8.5 s at 200,000 and 52 to 55 s at a
  million.
- **One penalty per side.** A second penalty is the penalty of the targets:
  `deblais.unbalanced.solve(x, y, a, b, deblais.KL(0.1), deblais.TV(0.5))`,
  of two kinds if you wish; `Options::unbalanced_target` and
  `MatrixOptions::unbalanced_target` in C++. `deblais.Fixed()` is a side that
  keeps its masses, as in balanced transport, and a weight of zero makes a
  side free of charge.
- **A penalty for each side of the total variation**, for point clouds,
  grids, cost matrices and compiled costs, with every method and with
  integer flows. The side that pays more never holds more than its masses.
  The side that pays less may: a unit that the other side would lack is
  created on its nearest point when the cost to it plus the smaller penalty
  is less than the larger one. With `deblais.Fixed()` every point of that
  side is served in full. The problem is reduced exactly to the one of a
  single penalty, on costs lowered point by point, and keeps its
  certificate. See [a penalty for each side](https://keckj.github.io/deblais/unbalanced-transport/#a-penalty-for-each-side).
- **A penalty of your own, still experimental.**
  `deblais.Divergence(function, weight)` takes a convex divergence as a
  Symox expression or as a Python function compiled by Numba, and
  `Options::penalty_function` takes a C++ lambda. The divergence may have a
  ceiling, reached with a finite or an infinite slope, also below the mass
  of the point; a floor above zero; corners and linear pieces; and a minimum
  elsewhere than at the mass of the point. Two sides that share no total
  mass are refused before any computation. The plan is the fixed point of
  quadratic problems tangent to the divergence, and a plan returned as
  `optimal` is certified by the divergence itself: on 1728 cases, from
  3 x 4 to 120 x 90 points, 16 shapes of penalty and weights from 0.007 to
  7, no plan is wrongly called optimal. A formula is differentiated and
  compiled into one kernel, as fast as a C++ lambda: an evaluation of the
  Hellinger penalty takes 4.5 ns, of Kullback-Leibler 7.6 ns. Under Burg's
  entropy and the Hellinger distance, eight threads, 100,000 points a side
  with clouds 0 to 0.15 apart take 3.1 to 4.9 s, and a million points a side
  under Burg's entropy take less than a minute. See
  [a penalty of your own](https://keckj.github.io/deblais/unbalanced-transport/#a-penalty-of-your-own):
  the three forms it takes, what it must satisfy, and how it is solved.
- **Kullback-Leibler, quadratic and your own penalties on a cost matrix.**
  `unbalanced.solve_matrix` takes `deblais.KL`, `deblais.L2` and
  `deblais.Divergence`, for both sides or one for each, on a dense matrix
  of nonnegative costs, which need come from no geometry; gradients by the
  costs, the masses and the penalties follow as for `solve`. In C++,
  `MatrixOptions` gains `penalty`, `penalty_function` and
  `penalty_function_target`, read by `solveMatrix` on a `DenseMatrix`. A
  sparse matrix and a compiled cost keep the total variation, and say so.
  See [on a matrix of costs](https://keckj.github.io/deblais/unbalanced-transport/#on-a-matrix-of-costs).
- **Seven examples**, each with its page and its figure: the growth of a
  population of cells between two snapshots, with the Kullback-Leibler
  penalty and fixed targets (`examples/population_growth.py`); the prices
  of a grain between farms and towns, with the quadratic penalty and one
  slope per side (`examples/grain_markets.py`); a zoo of eight divergences
  on the same shapes (`examples/penalty_zoo.py`); the growth of cells with
  a ceiling of one division (`examples/growth_ceiling.py`); a palette whose
  colours are used within a range (`examples/palette_range.py`); queues at
  counters with the price of anarchy (`examples/queue_anarchy.py`); and the
  stocks of shops under a random demand (`examples/newsvendor_map.py`).
- **An interactive example of unbalanced transport**:
  [leaving the concert](https://keckj.github.io/deblais/concert-exit/). 14,000
  people and 12,000 seats at seventeen stops, under the three built-in
  penalties and eight weights each: 24 exact plans, computed by
  `examples/concert_exit.py`.
- **The tests of POT that apply to deblais** are ported in
  `tests/python/test_pot_suite.py`: 62 cases from the tests of its exact,
  partial and unbalanced solvers, each with the name of the test it comes
  from. The tests left out are listed at the top of the file with the reason.

### Changed

- **The tests, the examples and the Python module build under strict
  warnings**, turned into errors by the continuous integration: `-Wall
  -Wextra -Wpedantic -Wshadow -Wconversion -Wdouble-promotion -Wcast-qual
  -Wcast-align -Wformat=2 -Wundef -Wimplicit-fallthrough
  -Wmissing-declarations -Wredundant-decls` and others, with GCC 13 and 14,
  with and without OpenMP. A program that includes the headers under these
  flags compiles without a warning.
- **The sources follow one format.** The C++ is formatted with clang-format
  14 under the repository's `.clang-format`, the Python with black at 120
  columns. `tools/format.sh` applies both, `tools/format.sh --check` is run
  by the continuous integration.

### Fixed

- An optimal plan on a cost matrix was returned as `stalled` when its
  potentials are far above its cost: a dear arc that carries little mass, or
  a sparse matrix whose plan leaves parts that no shipment joins. The
  rounding of the dual objective is now measured at the scale of the
  potentials. The plan and its cost were right.

### Performance

- On a cost matrix, masses that span hundreds of orders of magnitude are
  solved 2 to 4 times faster. A plan in double precision loses the smallest
  of them, and the simplex that follows on exact flows now starts from that
  plan instead of starting over.

## 1.4.2 (2026-12-10)

Version 1.4.2 fixes three defects found by a differential fuzz of the
solver: 41,621 random problems, every method on each. No plan had a wrong
cost; one problem never returned and two optimal plans were returned as
`stalled`.

### Fixed

- **A partial plan that never returned.** With `method="simplex"`, points
  without mass and tiny costs, the potentials of these points were lowered
  one unit in the last place at a time from a bound rounded term by term,
  for up to 1e14 steps. They now start from the exact difference: the
  problem that did not end, 1237 by 1975 points on a line, takes 0.04 s.
- **Optimal partial plans returned as `stalled`.** The dual test of a
  partial plan measured its gap against the objective alone. When the
  potential of the mass is far above the mean cost of a unit, the source
  and target potentials cancel it in the dual and their roundoff exceeded
  the tolerance. The potential of the mass now enters the scale of the
  test. The plans and their costs are unchanged.
- **Optimal balanced plans returned as `stalled` on aligned points.** For
  an exponent other than 2, aligned points in dimension 2 or 3 and more
  than a million pairs, a certified plan was replaced by the plan of the
  projection on a line, cheaper within rounding only and without a
  certificate. A certified plan is now left only for one cheaper by more
  than 1e-12 of its cost.

## 1.4.1 (2026-12-10)

Version 1.4.1 fixes the automatic choice of the method for partial and
unbalanced transport, which was slow on a line and on small clouds.

### Fixed

- **Partial and unbalanced transport on a line and under 4000 points.**
  `method="auto"` took `"line"` in dimension 1 and `"simplex"` for small
  clouds in the other dimensions. Both start such a plan from scratch, which
  is slow when the mass has to travel. It now takes `"multiscale"` in
  dimension 1 and under 4000 points, and `"decomposition"` above, as before.
  A partial plan between 2000 points on a line, one cloud shifted by 0.3,
  takes about 0.03 s in place of 12.6 s on 4 threads; between 2000 points
  of the plane, about 0.09 s in place of 1.2 s. The plans and their costs are
  the same, and balanced transport is unchanged. `"line"` and `"simplex"` can
  still be asked for by name: they stay the fastest when the mass stays where
  it is.

## 1.4.0 (2026-12-08)

Version 1.4.0 adds unbalanced transport with total variation penalties: each
side may keep mass at a price, and the solver chooses the amount that moves.
The plans are exact, as for balanced and partial transport.

### Added

- **Unbalanced transport with total variation penalties.** Pass the penalty
  to `deblais.solve(x, y, a, b, unbalanced=penalty)`, `solve_grid`,
  `solve_matrix`, `solve_jit`, `wasserstein2` and `tune` in Python, or set
  `Options::unbalanced` and `MatrixOptions::unbalanced` in C++. The plan
  minimizes the transport cost plus the penalty times the mass that each
  side keeps: a unit moves while it costs less than twice the penalty, and
  the solver chooses the amount. The plans are exact and certified, and
  `plan.cost` is differentiable with respect to the positions, the masses
  and the penalty. One solve replaces the bisection on the amount of a
  partial plan. The costs must be nonnegative. The methods of partial
  transport apply, multiscale start and domain decomposition included: the
  coarse levels and the cells solve problems with the same penalty, so a
  large geometric problem is solved as fast as a partial one. See the
  page [Unbalanced transport](https://keckj.github.io/deblais/unbalanced-transport/).

### Examples and documentation

- The cut and fill and particle tracking examples now use unbalanced
  transport, one solve instead of a bisection. A third one dispatches
  drivers to ride requests, and earns 10 % more than the nearest driver
  first.
- Two new examples use partial transport: rebalancing bike stations
  overnight, with the number of bikes a crew can move, and the free
  boundaries of Caffarelli and McCann, which part of two shapes moves as
  the amount grows. A film grows the amount by steps of 1 % until the
  second shape is full.
- A fourth interactive demo,
  [particles in two vortices](https://keckj.github.io/deblais/two-vortices/):
  48 frames of 2 000 particles, linked by unbalanced transport and by the
  closest pairs first for 33 largest displacements, with the wrong and the
  missed links against the truth of the simulation.

### Fixed

- A partial simplex could exchange two arcs of equal reduced cost forever
  when the potentials had been shifted many times: the test that an arc
  only enters below the rounding of its own terms now counts both parts of
  each potential. This happened with aligned points at `p = 1` and a large
  unbalanced penalty.

### Performance

- **Partial and unbalanced plans between clouds apart.** The potentials of
  the targets then follow the displacement, and the box bounds of the scans
  that certify a plan said little: for `p = 2` they now follow the slope of
  the potentials, as the centring of the clouds does for a balanced plan.
  The coarsest level of the multiscale start has 100 points for these
  plans, since it starts without a plan and takes many pivots across a gap.
  Two clouds of 100 000 points, apart by more than their width, take 8 to
  13 seconds with 8 threads instead of 15 to 30.

## 1.3.0 (2026-12-08)

Version 1.3.0 adds partial transport: a prescribed amount of mass moves, and
the solver chooses which. The masses of the two sides become capacities,
whose totals need not agree. The plans are exact, as for balanced transport.

### Added

- **Partial transport between point clouds and grids.** Pass the amount to
  `deblais.solve(x, y, a, b, m=amount)`, `solve_grid`, `wasserstein2` and
  `tune` in Python, or set `Options::transported_mass` in C++. A source
  ships at most its mass, a target receives at most its mass, and the plan
  carries the amount at the least cost. Every method has a partial version,
  and automatic selection covers them: Monge pricing on the line, the
  network simplex, a multiscale start that knows the mass left in place, and
  a decomposition whose local problems are partial too.
  `recipe(dim, n, m, partial=True)` reports the choice. Auctions and auction
  races do not apply to partial plans. The cost matrix is never stored.
- **Partial transport with matrix and custom costs.** `solve_matrix` and
  `solve_jit` take the same `m=amount`, and the C++ matrix and callable
  solves take `MatrixOptions::transported_mass`. With sparse costs, the
  solve raises an error when the stored routes cannot carry the amount.
- **The price of mass.** A partial plan returns `transported_mass`, the
  amount that was used, and `potential_mass`, the multiplier of the amount:
  the cost of the last unit of mass, and the derivative of the optimal cost
  with respect to the amount. No shipment of the plan costs more per unit.
  The potentials of the two sides are the derivatives with respect to the
  capacities. A bisection on the multiplier solves the problem where a
  price per unit is known instead of an amount.
- **Certificates.** A partial plan is returned as `optimal` after its
  capacities, its shipped amount and the dual inequalities of every pair
  were checked with exact sums, and as `stalled` otherwise.
- **Amounts and capacities.** An amount within the rounding of a
  floating-point sum of the smaller total, such as `m=b.sum()`, uses that
  exact total, and no capacity is changed. `flows="integer"` needs integer
  capacities and an integer amount. Atoms without capacity are left out of
  the solve, and their potentials are completed afterwards.
- **Gradients with PyTorch.** The cost of a partial plan is differentiable
  with respect to the positions, the capacities, the amount and a dense
  cost matrix.
- **Position gradients for custom costs.** Symbolic SymPy and Symox JIT
  costs are differentiable with respect to the positions in PyTorch, and
  C++ costs take a `cost_grad` callback. The derivatives are evaluated on
  the occupied arcs of the plan only, support higher derivatives with
  respect to the coordinates, and keep the native forward cost. Balanced
  and partial solves both support them.

### Examples and documentation

- A page presents [partial transport](https://keckj.github.io/deblais/partial-transport/):
  the problem, the amount, the potentials and the price of mass, the
  methods and the limits.
- Three examples use it: [cut and fill](https://keckj.github.io/deblais/cut-and-fill/)
  on a building site with a spoil heap and a borrow pit,
  [rigid registration](https://keckj.github.io/deblais/registration/) of a
  shape with a scan that holds a part of it among clutter, and the
  [tracking of particles](https://keckj.github.io/deblais/particle-tracking/)
  that appear and vanish.
- Every example has its own page, and the
  [overview](https://keckj.github.io/deblais/examples/) sorts them into
  optimal transport and partial optimal transport. The menu of the site is
  grouped into a user guide, custom costs, examples, interactive demos,
  performance, the API reference and the literature.
- The tests compare small partial and balanced problems with
  [POT](https://pythonot.github.io), which joins the `test` extra.

### Performance

- The pruned pricing on the CPU has a third level of bounds: a row first
  rules out sets of 32 groups of targets, then the groups, then the blocks.
  Large point clouds solve faster and return the same plans, in balanced
  and in partial transport.
- The exact sums of the certificates are faster where `long double` is the
  80-bit x87 format: the rounding tail of a product comes from a Dekker
  split instead of the software `fma` of the C library. The sums are
  identical bit for bit.

## 1.2.3 (2026-12-04)

- Fix two data races of the parallel code. During the parallel bidding of
  an auction (from 4096 bidders on), threads read the price of a target
  while another thread lowered it under its lock. During a pool simplex
  with pricing helpers (at least two threads, and 100 000 sources, or
  20 000 when neither cloud reaches 300 000 sites), the helper threads read
  the spanning tree and the pools while the pivoting thread changed them.
  The helpers discarded these results, but under the C++ memory model such
  reads are undefined behaviour. These shared accesses are now relaxed
  atomic loads and stores. The pivots made without helpers keep plain
  accesses, compiled separately, and a solve on one thread runs as fast as
  before.
- Fix a `stalled` status, and a second complete solve, on clouds that are
  translates of each other up to rounding, such as `y = x + 1000` with the
  squared distance. Each cloud is centered on its own mean, so the internal
  problem only costs rounding errors. The final pricing threshold was
  tightened to `1e-10` times this internal cost, far below the rounding of
  the reduced costs. The threshold is now relative to the cost of the
  caller's plan, which adds the mass times the squared distance between
  the two means. On 5000 points translated by `(1000, 1000)`, the solve
  returns `optimal` after two passes instead of `stalled` after three, in
  27 ms instead of 72 ms on one thread.

## 1.2.2 (2026-12-04)

- Fix solves of real masses that took about an hour instead of seconds.
  After the simplex, each site's marginal was checked at a relative
  tolerance of `1e-9`. The flows of the tree carry a few ulp of the total
  mass, which exceeds that tolerance on a site below about `1e-6` of the
  total. The solver then rebuilt the plan from a one-dimensional
  projection and returned the same plan. The check now accepts a
  difference of up to 64 ulp of the total mass when it stays below `1e-6`
  of the site's mass. An atom smaller than that rounding is still
  recovered. On the DOTmark MicroscopyImages pairs 1002-1008 and 1005-1006
  at 512 × 512, a single-threaded solve takes 19 s and 13 s instead of
  more than an hour.

## 1.2.1 (2026-12-01)

Version 1.2.1 is the first public release of the 1.2 series. It includes
the changes from the [1.2.0 source tag](https://github.com/keckj/deblais/tree/v1.2.0),
whose PyPI publication was cancelled.

### Added

- **Dense and sparse cost matrices.** Pass precomputed unit costs to
  `deblais.solve_matrix(C)` in Python or `deblais::solveMatrix` in C++.
  Dense inputs allow every pair. In CSR, a listed zero is a free route
  and an omitted pair is forbidden. The solver reports infeasible marginals
  on the supplied routes. Dense PyTorch inputs support gradients with
  respect to the cost matrix.
- **Custom costs in C++17.** `deblais::solveCost` accepts a callable on
  source and target indices. `deblais::solveCost<D>` passes the coordinates
  of each pair of points to the callable. Both evaluate costs on demand.
- **JIT costs in Python.** `deblais.solve_jit(x, y)` compiles squared
  Euclidean distance for the input dimension, including dimensions above
  the precompiled wheel limit of eight. For a custom cost, pass a trusted
  C++17 lambda string or a scalar expression built with `deblais.symbols(d)`
  (SymPy) or `deblais.symbols(d, backend="symox")`. Both symbolic packages
  are optional. The JIT runs on Linux, uses the original float64 coordinates
  and requires a C++17 compiler. Compiled kernels are reused across Python
  sessions. `deblais.clear_jit_cache()` clears the cache.

### Examples and benchmarks

- The guides include a [symbolic cost](https://keckj.github.io/deblais/symbolic-costs/),
  [sparse routes in SciPy](https://keckj.github.io/deblais/sparse-costs/) and
  [dense costs computed on a GPU in 10,000 dimensions](https://keckj.github.io/deblais/dense-costs/).
  The [performance guide](https://keckj.github.io/deblais/performance/#dimension)
  documents the near-quadratic runtime measured for the geometric simplex
  on uniform clouds in 10,000 dimensions.

### Fixed

- Local auction sweeps preserve weighted marginals. A 64-site regression
  with alternating masses of one and two now retains all 96 units of mass.

- A geometric plan could pass `certify().optimal()` when an expensive,
  unused arc masked a dual violation. The full check now also compares the
  primal objective to the value of a dual adjusted for each row's violation.
- The verifier accumulates reduced costs before rounding the gap for display.
  On two clouds separated by `2^28`, it now detects the two extra units
  of squared cost in the swapped plan at zero tolerance.
- The full certificate checks each site's marginal relative to its own mass.
  Its objective and marginal sums retain rounding residuals, including when
  the two input totals differ or the potentials share a large offset.
  At zero tolerance, omitted masses are checked as exact uniform probabilities.
  The verifier also retains marginal residuals on platforms where
  `long double` has the same exponent range as `double`. It reports an
  infinite bound when it cannot bound the repair cost at working precision.
  The new `marginal_cost_bound` accounts for the cost of restoring tiny
  missing shipments across expensive routes.
- For Euclidean distance, the verifier retains small differences that can
  disappear on a very long arc. For other positive powers, uncertainty in
  evaluating an arc enters the reported gap. Near unit distance, the solver
  and verifier preserve the distance correction before raising it to a very
  large power. On platforms with binary64 `long double`, the full check
  also examines squared prices above the floating-point range and retains
  small residuals when checking a Euclidean distance against the dual.
- Geometric simplex pricing tightens its final reduced-cost threshold when a
  distant point makes the usual threshold large relative to the cost shipped.
  At that threshold it checks the cost change around a candidate pivot's
  cycle when rounded potentials could make both directions look profitable.
  The squared-distance filter sends borderline candidates to double precision
  when its single-precision comparison would underflow or overflow. A
  change of coordinate scale lets the simplex handle extreme unit prices
  and check the returned plan in the original cost units. When an unused
  route overflows, the solver can retry with a price scale taken from a
  feasible plan. This recovers finite objectives on separated point clouds.
- A geometric solve retries with exactly representable shifts when centering
  merges distinct points. The simplex checks small real marginal masses
  individually. On the line, the merge retains small positive flows and
  checks the returned potentials in linear time after sorting. On unequal
  totals, the monotone merge retains the original target mass ratios.
- C++ and Python grids round each coordinate after adding the origin to the
  index times the spacing. This preserves coordinates when the two terms
  nearly cancel and when only their intermediate product overflows.
- The squared-cost grid transform now contracts axes before expanding others.
  Its temporary grids stay within the larger input cell count even for two
  narrow images oriented along different axes. Parallel grid detection also
  handles coincident coordinates without racing on a shared cell.
- Local auctions can terminate on clouds with a constant first coordinate.
  Geometric distances with a positive power avoid overflow and underflow
  from squaring coordinates before taking the requested power.
- Dense, CSR and callable solvers check their duals in the original cost
  units. They can refine an uncertain solution and report `stalled` when
  the objective remains numerically unresolved. They sum signed prices
  against the normalized shipments before rounding each returned flow,
  preserving zero objectives when positive and negative costs cancel.
  Large offsets shared by a row or column can hide a cheaper assignment.
  The solver checks the occupied routes against the original prices in
  this case.
- Sparse matrix solves detect insufficient capacity on a set of routes even
  when the missing flow is a tiny fraction of the total mass. A second
  simplex pass with higher-precision flow updates recovers small shipments
  when ordinary arithmetic loses a positive marginal.
  SciPy DIA inputs preserve zero-price routes on stored diagonals, including
  in rectangular matrices. Missing diagonal entries remain forbidden.
- The Python solvers check input shapes and marginal lengths before copying
  arrays or converting sparse costs to CSR. An invalid shape on a NumPy view
  or a sparse matrix with very few entries could previously trigger a large
  allocation. Grid solves check both input shapes before building coordinates.
  Complex coordinates, masses, prices and projected labels now raise
  `ValueError` before conversion to real numbers.
- Normalizing unequal mass totals preserves representable target masses,
  including when their scaling factor overflows or underflows in double
  precision. The balance check resolves differences near the requested mass
  tolerance before rounding either total. Swapped solves use the original
  source's mass units. In 1D, a normalized subnormal shipment that loses
  significant relative precision raises a range error.
- When a geometric unit cost lies outside the normal range of a double, the
  solver retains representable weighted objectives and reports a range error
  if the objective itself overflows or a positive objective rounds to zero.
  Small shipments are combined before rounding the total, including when a
  contribution decides between two adjacent subnormal values.
- PyTorch preserves the native objective with gradients enabled, including
  mixed input types, and differentiates the target mass normalization.
  Coordinate gradients retain the shipment mass when a geometric unit cost
  overflows and preserve distance corrections magnified by a large exponent.
  Contributions from multiple routes at the same point are summed with
  extra precision when cancellation would erase the gradient.
  Normalized mass gradients retain small terms in weighted sums of signed
  potentials. Second derivatives of the Euclidean cost preserve curvature
  near coordinate axes, including the zero curvature of absolute distance
  away from the origin in one dimension.
  Point clouds, masses and dense cost matrices accept bfloat16 tensors.
  `Plan.assignment()` checks both endpoints of the permutation.
  `Plan.map()` retains representable barycentres for half-precision inputs
  and for rows with very different mass and coordinate scales. It also
  handles cancellation between signed target values and between gradient
  contributions at a common target. In PyTorch, calling `plan.map()`
  propagates gradients to the original target coordinates with the
  shipments held fixed. Mixed inputs
  accept NumPy views with reversed strides or a non-native byte order,
  extended-precision floats and arrays of decimal numbers.
- Symox JIT costs support expressions containing named constants. SymPy
  periodic costs preserve the sign convention of `Mod`.
  Eviction and `clear_jit_cache()` release compiled libraries once the last
  call using each library has returned. A rebuild after a purge can coexist
  with calls still using the previous kernel.
- A CMake package built with OpenMP disabled can be consumed without OpenMP,
  including when its parent project discovers OpenMP independently.

## 1.1.1 (2026-11-30)

- Fix a false positive in `certify<D>` on translated grids with squared
  Euclidean cost. The shared grid transform now computes parabola crossings
  relative to their centres. On the reported 32 × 16 grid shifted by
  `2^40`, the verifier detects the dual violation of 2 and rejects the plan.

## 1.1.0 (2026-11-30)

- Automatic mode perturbs nonuniform integer masses to reduce degenerate
  simplex pivots and recovers exact flows for the original masses.
  `flows="integer"` selects integer arithmetic throughout.
- Optional `race_auction` in C++ and Python splits the thread budget between
  two assignment decompositions, with and without auctions. The first optimal
  plan stops the other solve. The auction branch can try a final auction after
  repeated local aborts. `auction_won` identifies the returned branch.
  The mode is off by default. Concurrent solves each allocate working memory,
  and peak memory can exceed twice that of the faster single solve.

## 1.0.0 (2026-11-29)

The interface is now stable: later 1.x versions only add features.

### Added

- **Reverse bids**: `Options::reverse_bids` (`reverse_bids=` in Python)
  alternates forward and reverse bids in the auctions of assignment problems
  (forward / reverse auction of Bertsekas and Castañon). It ends the price
  wars of a concentrated cloud against a spread out one: a million Gaussian
  points against a million uniform points in the plane go from 300 s to 20 s
  on 16 threads. On clouds in clusters it can take two to three times longer, so it is off by
  default; `tune` tries it.

### Changed

- **Flows**: uniform masses on clouds of different sizes now take real flows
  by default, integer flows only on request (`flows="integer"`). From 200 000
  to 800 000 points, the solve is 1.3 to 2.6 times faster.

### Documentation

- The [performance page](https://keckj.github.io/deblais/performance/) and the
  README say that the time depends on the shape of the clouds as much as on
  their size, with a table of assignment problems of a million points
  (13 s between uniform clouds, 340 to 1 090 s between clusters or folded
  curves).
- A bibliography by problem, in French.

## 0.3.0 (2026-11-29)

### Added

- **Grids**: `deblais::solveGrid` and `deblais::Grid<D>` in C++,
  `deblais.solve_grid` in Python, solve the transport between two grids of
  masses (images, volumes), with their own shapes, spacings and origins. The
  cells are indexed row-major (NumPy order), and empty cells are allowed.
- **Separable c-transform on grids.** When both clouds fill a regular or
  rectilinear grid (any order of the points) and the cost is the squared
  distance, the potentials of the zero-mass points are completed and
  `certify` checks all the pairs by lower envelopes of parabolas, one axis
  after the other: linear in the number of cells instead of quadratic. On
  two DOTmark images of 512 x 512 pixels, the completion goes from 6.6 s to
  2 ms and `certify` from 10 s to 5 ms, so whole images cost the same as
  their non zero pixels. The same transform skips the last pricing pass of
  the simplex when it proves that no arc is violated.
- **Orientation**: `Options::orientation` (`orientation=` in Python) chooses
  which cloud the solver treats as the sources: `automatic`, `as_given`,
  `swapped`. In automatic mode, assignment problems of 50 000 points and more
  per cloud in dimension 2 and above are swapped when the sources are
  concentrated, so that the auctions bid from the spread out cloud: 500 000
  Gaussian points against a uniform cube are solved about 6 times faster.
  The plan is always returned from `source` to `target`; `Stats::swapped`
  (`stats["swapped"]`) tells how it ran. `tune` also tries both directions.

### Changed

- **Faster auctions after price wars.** The search of the best targets of a
  bidder bounds whole blocks of targets with an affine minorant of the
  prices, much tighter than the distance to the block when the prices of a
  block differ a lot, and starts from the block of its current target.
- **The auction is turned off later.** It now takes three failed auctions
  *and* failures above 5 % of the auctions started (with a grace of a few
  hundred auctions): a few price wars early on no longer turn it off for the
  whole solve, which cost up to 4 times on concentrated clouds.
- The domain decomposition splits up to three coordinates in dimension 3
  and above, instead of two.

## 0.2.0 (2026-11-28)

### Added

- **Costs `|x - y|^p`**: the option `p` (`Options::p` in C++, `p=` in
  Python) solves the transport for any power of the Euclidean distance,
  `p > 0`, with every method (closed form on the line for `p >= 1`).
  The plan, its cost, the potentials and `certify` use the same exponent;
  `Plan::p` records it. The PyTorch gradients follow the exponent.
- The default stays `p = 2`, and only `p = 2` keeps the single precision
  filter of the pricing: its speed is unchanged.

### Notes

- **The automatic mode is tuned for `p = 2`.** For another exponent it is
  slower than the plain simplex up to a few thousand points, and the best
  method changes from one problem to the next: run `tune` once on a typical
  problem and reuse its options. Measurements in the
  [documentation](https://keckj.github.io/deblais/automatic-mode/#other-costs).
- `wasserstein2` keeps the squared distance and refuses another `p`.

## 0.1.0 (2026-11-28)

First version: exact optimal transport between point clouds for the squared
Euclidean cost, as a header-only C++17 library and a Python package.

### Added

- **C++ library** (`#include <deblais/deblais.hpp>`): `deblais::solve`
  returns an optimal sparse plan, its cost and the Kantorovich potentials, in
  dimension 1 and above. No dependency; OpenMP is used when available.
- **Four exact methods**: closed form on the line, network simplex with
  column generation (the cost matrix is never stored), multiscale warm start,
  and parallel sweeps of a domain decomposition. An auction replaces the
  simplex on the levels of assignment problems; it gives the problem back to
  the simplex when it starts a price war (clustered clouds).
- **Automatic mode**: the method, the arithmetic of the flows (integer or
  real) and the parameters are chosen from the dimension, the sizes and the
  masses. `deblais::recipe` tells what will run.
- **Tuning**: `deblais::tune` (`deblais.tune` in Python) times solves of the
  given clouds and returns the fastest options on this machine (method,
  threads, coarsest level of the multiscale start, auction, sweeps).
- **Certificates**: `deblais::certify` measures the marginals, the duality
  gap and the dual feasibility of a plan.
- **Python package**: `deblais.solve` and `deblais.wasserstein2` for NumPy
  arrays and PyTorch tensors (any device, differentiable cost), with sparse,
  dense, barycentric map and assignment views of the plan.
- The Python module shares the OpenMP runtime of PyTorch when PyTorch is
  installed.
- Documentation, with a page on the twin project
  [remblais](https://github.com/keckj/remblais) (entropic transport on GPUs).
