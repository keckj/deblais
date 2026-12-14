# Automatic mode

These rules apply to geometric clouds and grids in balanced and partial
transport and with total variation (`TV`), including one fixed side.
[Other unbalanced penalties](unbalanced-transport.md#source-and-target)
use the forest simplex with real flows. Leave `method="auto"` for those
solves. They report `"simplex"` in `plan.method`. Matrices and
[compiled costs](symbolic-costs.md) have their own rules.

## The rule

With `method="auto"` (`Method::automatic` in C++), the size-based
prediction uses the larger of the two counts. Use the active counts when
zero masses are left out. The spread of the clouds can change the choice
for balanced transport, as described below.

| Problem | Method | Parameters |
| --- | --- | --- |
| Balanced on a line, \(p \ge 1\) | `line` | Closed form |
| Other balanced problems below 500 points in dimensions 1 and 2, or below 2,000 in higher dimensions | `simplex` | From scratch |
| Other balanced problems at or above the threshold | `decomposition` | Multiscale start and two sweeps per level |
| Partial or `TV`, on a line or below 4,000 points | `multiscale` | Multiscale start, then the simplex |
| Partial or `TV`, otherwise | `decomposition` | Multiscale start and two sweeps per level |

The default cell size is 384 sources below 300,000 points, 512 otherwise.
With `sweeps=0`, `decomposition` becomes `multiscale`. The coarsest level
size `min_size` is 100 for partial transport and `TV`. For balanced
transport it is the largest of 100, 300, 1,000 and 3,000 that fits into
a sixth of the larger cloud, with a minimum of 100.

A few more decisions do not depend on the method:

- **Flows** use integer units for eligible integer masses, and also for
  balanced assignments with uniform masses. A partial plan also needs
  an integer amount for integer flows. The simplex breaks ties
  in nonuniform integer masses by a small perturbation and restores the original
  marginals exactly. Other masses use doubles.
- **Auction** applies to balanced transport. When there are as many
  targets as sources with uniform masses
  (an assignment problem), the levels of the multiscale start are solved by an
  auction instead of the simplex.
- **Orientation** can swap equal-sized clouds with uniform masses in
  dimension 2 and above, from 50,000 points per cloud. With `auction=True`
  and a multiscale or decomposition start, the solver treats the targets
  as the sources when the sources are concentrated (their typical neighbour distance, on a
  sample, is below 0.8 times that of the targets). The plan is returned from
  `source` to `target` either way, and `Stats::swapped` tells which way it
  ran. `Options::orientation` forces either direction.
- **Spread out clouds**: from dimension 6, for the cost \(|x - y|^2\), balanced,
  up to 100,000 points on the larger side (16,000 for an assignment problem),
  the solver estimates the intrinsic dimension of each cloud from the
  distances to the 24 nearest neighbours of 2,048 of its points ([Levina and
  Bickel, 2004](https://proceedings.neurips.cc/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html)).
  When both read 5.5 or more, the multiscale start has little to coarsen and
  the plain simplex runs instead of `decomposition`: 1.4 to 2.8 times faster
  from dimension 8 to 32. A Gaussian in dimension 6 reads 5.6, a uniform cube
  5.0 in dimension 6 and 5.8 in dimension 7, and clouds near a surface read 2
  to 4 even in dimension 16: they keep `decomposition`, which wins there.
  `recipe()` does not read the points and does not show this choice.
- **Grids**: when both clouds fill a grid (an image, a volume) and the cost is
  the squared distance, the potentials of the empty cells are completed by a
  separable \(c\)-transform, linear in the number of cells, and the last
  pricing pass of the simplex is skipped when that transform shows that no
  arc is violated. For grids of different shapes, the transform contracts
  axes before expanding them. Each intermediate grid has at most as many
  cells as the larger input, even for a row of pixels mapped to a column.

Inside the simplex, the dynamic trees and the pricing helper threads switch on
by themselves on large problems.

To see the choice without solving:

```python
deblais.recipe(3, 1_000_000, 1_000_000)
# Options(method='decomposition', sweeps=2, cell=512, min_size=3000)
```

```cpp
const deblais::Recipe r = deblais::recipe(3, 1000000, 1000000);
```

For partial transport or total variation use `partial=True` or
`unbalanced=True`, respectively, in `deblais.recipe`. After a solve,
`plan.method` is the method that ran.

## Where the threshold comes from

The threshold was measured. Times in seconds of the three methods, on uniform
clouds in the unit square with as many sources as targets, on 8 threads of a
desktop machine (Intel, 8 cores); best time in bold:

| Points | `simplex` | `multiscale` | `decomposition` |
| ---: | ---: | ---: | ---: |
| 1,000 | **0.018** | | 0.07 |
| 3,000 | 0.10 | **0.06** | **0.06** |
| 6,000 | 0.15 | 0.13 | **0.07** |
| 12,000 | 0.47 | 0.38 | **0.14** |
| 25,000 | 3.7 | 1.5 | **0.2** |
| 50,000 | 12.8 | 4.5 | **1.1** |

The plain simplex wins on small problems, where building the levels of a
multiscale start costs more than the solve. From a few thousand points on, the
domain decomposition wins and the gap widens quickly. The same order holds in
dimension 3 and with random masses (20,000 points: 2.1, 3.3 and 0.77 s), and
on a single thread (40,000 points: 2.8 s for `multiscale`, 1.7 s for
`decomposition`).

`multiscale` alone was never faster than `decomposition` in these measurements: it remains
available as an explicit method, but the automatic mode does not choose it
for balanced problems.

The small sizes were then measured more finely on a 192-core node (AMD EPYC
9654): 500 to 20,000 points, dimensions 2 and 3, five shapes of clouds,
uniform and random masses, 1 to 192 threads, every method and coarsest level.
A multiscale start with a small coarsest level beats the plain simplex from
500 points in the plane and from 2000 points in dimension 3. Compared with a
coarsest level of 3000 points everywhere, the size-dependent `min_size` makes
the automatic mode 1.2 to 3 times faster from 1000 to 10,000 points in the
plane (geometric mean over the problems), and up to 1.3 times in dimension 3.
The plain simplex remains faster on some problems of a few thousand points
with uniform masses and 64 threads or more.

From 10,000 to 100,000 points, cells of 384 sources and pricing helper threads
from 20,000 sources save 7 to 25% on 16 threads; they cost 1 to 2% from a
million points on, so from 300,000 points the automatic mode keeps cells of
512 sources and starts the helpers at 100,000 sources.

These timings come from one machine and one family of problems. If your
problems are very different (strongly clustered data, very unequal sizes),
time the methods once: the result is the same, only the time changes.

## Other costs

The rule above was measured for the squared Euclidean cost, \(p = 2\), and
the automatic mode applies it to every exponent (except `line` with
\(p < 1\), where the closed form does not hold and the thresholds
of dimension 2 apply). Only \(p = 2\) uses the single-precision filter when comparing
candidate arcs.

For \(0 < p \le 2^{-12}\), positive distances can have nearly identical
prices. The simplex subtracts their common constant when comparing routes
and handles coincident points separately. It checks the resulting basis in
the original cost units and increases precision on ambiguous cycles. This
check can examine every source-target pair, even when the initial plan
already has the optimal cost. The physical dual prices of a resolved basis
are always fully checked, even when `potentials=False` leaves them out of the
returned plan.

Very large exponents amplify rounding in distances close to one. For
\(p > 1024\), the geometric solver recomputes the shipped costs from the
original coordinates. If an unused route is so expensive that ordinary
pricing loses the differences between affordable routes, the solver can
retry with the prices of a feasible plan as its scale. This recovery can
examine every source-target pair, and keeps their row and column minima in
linear memory. A small shipment can also have a finite total cost when its
price per unit exceeds the range of a double. If the simplex fails to
recover the required flows or the resulting objective overflows, the solver
can run a simplex pass that stores price exponents separately and computes
the available flow on each cut exactly. When the potentials are available
and the problem has at most one million source-target pairs, the solver also
checks the dual against the original prices. Check `plan.status` before
using the objective as an optimum.

For other exponents the strategies of deblais still pay, but less, and the
best one depends more on the problem. Speed-up over the plain simplex on the
192-core node (16 threads, dimensions 2 and 3, four shapes of clouds,
uniform and random masses; geometric means, below 1 is slower):

| Cost | best method, 10,000 points | best method, 20,000 points | automatic mode, 2,000 points |
| --- | ---: | ---: | ---: |
| \(p = 0.5\) | 2.3 | 5.8 | 0.68 |
| \(p = 1\) | 2.0 | 5.4 | 0.65 |
| \(p = 1.5\) | 2.8 | 7.7 | 0.78 |
| \(p = 2\) | 4.0 | 11.4 | 1.17 |
| \(p = 3\) | 2.8 | 8.8 | 0.67 |

For \(p \ne 2\) the automatic mode is slower than the plain simplex up to a
few thousand points, and the winner among `multiscale` and `decomposition`
and their coarsest levels changes from one problem to the next. **For another
exponent, run `tune` once on a typical problem** and reuse its options:

```python
t = deblais.tune(x, y, p=1)
plan = deblais.solve(x2, y2, p=1, options=t.options)   # the exponent is not an option: repeat it
```

## Overriding

Any option you set is kept; the automatic mode fills in the others.

```python
deblais.solve(x, y, options=deblais.Options(method="simplex"))              # force a method
deblais.solve(x, y, options=deblais.Options(sweeps=3, cell=1024))           # tune the decomposition
deblais.solve(x, y, options=deblais.Options(auction=False, flows="real"))   # switch off the special cases
```

## Racing the auction and simplex starts

When the geometry of an assignment is unknown, `race_auction=True` runs two
domain decompositions at once: one builds its start with auctions, the other
with the simplex, and both finish with the same exact simplex. The first
branch to return an optimal plan stops the other.

In the auction branch, local auctions can stop early when bids make little
progress. If enough of them abort to turn the auction off, this branch can
still try one auction on the whole assignment, under the same bid limits.
`reverse_bids=True` allows reverse bids as well.

```python
plan = deblais.solve(x, y, options=deblais.Options(race_auction=True, threads=32))
plan.stats["auction_won"]  # True for the auction branch, False for the simplex-only branch
```

Here each branch gets 16 threads. The race needs memory for two solves: on
nine assignment geometries with 100,000 points per cloud and 32 threads, its
median peak resident memory was 1.7 times that of the faster single solve,
and some cases can exceed twice that peak.

The option applies when the method is `decomposition` and auctions are
enabled. Both sides must have uniform positive masses and the same number of
active points, at least 64 and more than the coarsest level size. Otherwise,
and with a single thread, a serial build or inside an active OpenMP region,
deblais runs the usual solve and `auction_won` is `None`.

In a race, `stats["seconds"]` lasts until both branches have stopped, and
the thread count is the total budget; the start time, pivot count and bid
count are those of the branch that returned the plan. A branch that stalls
leaves the other running, so it can still reach optimality. The C++
benchmark accepts `--race-auction=1`.

## Tuning for your clouds

The size thresholds of the automatic mode were measured on uniform clouds, and the best choice also depends
on the shape of the clouds and on the machine. `tune` measures instead: it
solves the problem in the automatic mode, then changes one choice at a time
and keeps a change when the solve gets faster by `margin` (3% by default).
The search considers

1. the method: simplex from scratch (up to 20,000 points), multiscale start,
   domain decomposition;
2. the number of threads, halved while the time stays within `margin` of
   the fastest time, or doubled when the solve gets faster;
3. the size of the coarsest level of the multiscale start, `min_size`, from
   100 to 30,000 points;
4. the auction and its reverse bids (`reverse_bids`) on assignments, and
   the orientation of the clouds in dimension 2 and above;
5. the sweeps and the cell size of the domain decomposition.

The search makes up to three passes through steps 2 to 5, with step 4
only on the first pass. It stops when the settings no longer change. Short solves are timed several times and the fastest time
is kept.

```python
t = deblais.tune(x, y)
t.options    # for instance Options(threads=16, method='decomposition', sweeps=2, cell=512, min_size=1000)
t.seconds, t.seconds_automatic
t.trials     # every configuration tried, with its time
t.plan       # the plan of x and y, already solved

for x, y in batches:   # many problems of the same size and shape
    loss = deblais.wasserstein2(x, y, options=t.options)
```

```cpp
const deblais::Tuning t = deblais::tune<2>(source, target);
const deblais::Plan plan = deblais::solve<2>(other_source, other_target, t.options);
```

`tune` returns a `deblais.Tuning`; `options=` takes its `options`, or the
`Tuning` itself. `deblais.unbalanced.tune` searches settings for `TV`.
With `KL` or `L2` it times the given settings only. These calls allow
different weights or one `Fixed` side. Python refuses mixed kinds,
`KLMixture`, `ExpSumDivergence` and `Divergence` for tuning.

Every configuration is an exact solve, timed one to seven times, and a
typical search tries 10 to 25 of them. `tune` pays off when many problems
of the same size and shape follow, as in a training loop. `max_seconds`
prevents starting another configuration once the
budget is spent. Zero means no limit. The gains are on small and
medium problems, where the best method and coarsest level depend on the shape
of the clouds and on the number of threads: from 500 to 10,000 points, the
automatic mode is 18% slower than the best configuration on average, more
than 1.7 times slower on one problem in ten, and up to 5 times on the worst
one. From 100,000 points on, the parameters change the
time by a few percent at most, and `tune` mostly finds how many threads are
worth using.
