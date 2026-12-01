# Performance

<!-- Cluster 1.2.1 status -->
The deblais 1.2.1 point-cloud campaign has been submitted to Cluster for dimensions 1–4 and sizes through 100 million points per cloud. The four AMD EPYC 9655 job requests are 1838619, 1838620, 1838621, 1838622. At the time of this snapshot, no timings from those jobs have returned. The point-cloud figures below still show the earlier campaigns.

The deblais timings below cover the complete `solve()`, including input
validation, point ordering, the multiscale start and the final simplex with
its optimality check when applicable. Runs use automatic mode unless a
setting is specified. Every run ended with the status `optimal`.

!!! warning "The geometry of the clouds matters as much as their size"
    Unless stated otherwise, the points are drawn uniformly in a cube: the
    optimal plan moves every point a short distance, which is the best case
    of the multiscale start and of the domain decomposition. Clouds in
    clusters separated by empty regions, or two clouds of different shapes,
    make the plan move mass far away, and can take 20 to 50 times longer at
    the same size (see [Clustered clouds](#clustered-clouds)).

<div class="grid cards" markdown>

-   <span class="big">1 000 ×</span>
    faster than the original network simplex on 16 threads, at 100 000
    points (450 × on one thread)

-   <span class="big">13 to 31 s</span>
    a million points against a million in the plane, 8 threads

-   <span class="big">\(n^{1.0}\) to \(n^{1.4}\)</span>
    growth of the time with the number of points, dimensions 1 to 4

-   <span class="big">linear memory</span>
    geometric costs are computed on demand: 8 TB saved at a million points

</div>

## Against network_simplex

deblais started from the network simplex of Nicolas Bonneel,
[network_simplex](https://github.com/nbonneel/network_simplex), the solver
behind `ot.emd` in [POT](https://pythonot.github.io). That solver stores the
dense cost matrix, and its search for the entering arc is parallelized with
OpenMP. Both were run on the test case of its `main.cpp`: \(n\) points drawn
in \([0, 100]^2\) after `srand(0)`, the same points as sources and targets,
random masses. network_simplex is timed on `run()` only, as in its
`main.cpp`; deblais on the whole `solve()`. Two AMD EPYC 9655, GCC 14.

| Points per cloud | network_simplex, 1 thread | network_simplex, 16 threads | deblais, 1 thread | deblais, 16 threads |
| ---: | ---: | ---: | ---: | ---: |
| 1 000 | 0.039 s | 0.091 s | 0.016 s | 0.012 s |
| 10 000 | 4.4 s | 3.4 s | 0.21 s | 0.092 s |
| 100 000 | 1 385 s | 658 s | 3.1 s | 0.62 s |
| 1 000 000 | | | 48 s | 8.5 s |
| 10 000 000 | | | 684 s | 142 s |

On one thread, deblais is 20 times faster at 10 000 points and 450 times
faster at 100 000: the original solver grows like \(n^{2.5}\), deblais like
\(n^{1.2}\). On 16 threads, deblais is 1 000 times faster at 100 000 points
and grows like \(n\). The original solver gains little from the threads,
2 times on 16 threads at 100 000 points, and it is slower on 16 threads than
on one below 5 000 points: it opens a parallel region for every block of its
pricing, which costs more than the block itself on small problems. The
dense cost matrix takes 80 GB at 100 000 points and 8 TB at a million. The costs agree to \(3 \times 10^{-5}\) relative,
the cost of network_simplex being the larger one: it accumulates the rounding
errors of its real flows.

<figure markdown>
![Time of network_simplex and deblais against the number of points](perf/comparison-light.png#only-light)
![Time of network_simplex and deblais against the number of points](perf/comparison-dark.png#only-dark)
<figcaption>network_simplex against deblais on 1 and 16 threads, on the
test case of network_simplex, log-log scale. The
dashed lines are the slopes <em>n</em>, <em>n</em><sup>2</sup> and
<em>n</em><sup>3</sup>; the exponent α of each curve is in the
legend.</figcaption>
</figure>

## Nonuniform integer masses

Automatic mode breaks ties in nonuniform integer masses and recovers exact
flows for the original problem. The paired benchmark below ran the prototype
with and without the perturbation on the same Cluster node (EPYC 9654,
192 pinned threads, job 1806852). Each pair used identical clouds and
masses, returned integer flows and reported the same optimal cost to the
printed precision.

| Points per cloud | Dimension | Integer simplex | With perturbation | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 000 000 | 2 | 24.81 s | 7.32 s | 3.39 × |
| 1 000 000 | 3 | 34.05 s | 15.02 s | 2.27 × |
| 1 000 000 | 4 | 106.52 s | 66.98 s | 1.59 × |
| 10 000 000 | 2 | 500.61 s | 85.35 s | 5.87 × |
| 10 000 000 | 3 | 519.25 s | 133.38 s | 3.89 × |

Times at one million are medians over seeds 1–3, with speedups computed
from the unrounded medians. At ten million the benchmark used seed 1.
The [per-seed timings, pivots and costs](data/integer-perturbation.csv) also
show how the gain changes with dimension. In 4D at one million, median
final-simplex pivots drop from 4.11 million to 1.22 million.

To reproduce a pair with the current library, run the same benchmark with
each flow setting.

```bash
export OMP_PLACES=cores OMP_PROC_BIND=spread
for flows in integer auto; do
  ./build/examples/deblais_bench --dim=4 --n=1e6 --masses=integer --threads=192 --seed=1 --flows="$flows"
done
```

## In short

The time of a solve grows like \(C\, n^\alpha\) with the number \(n\) of
points per cloud. The fits below use the deblais 1.0.0 measurements from
\(10^5\) points up to the largest size, on 192 threads:

| Dimension | Masses | \(\alpha\) | \(C\) (s) | Fitted on | \(10^5\) | \(10^6\) | \(10^7\) |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | assignment | 1.09 | \(4.4 \times 10^{-8}\) | \(10^5\) to \(10^8\) | 0.014 s | 0.15 s | 2.0 s |
| 1 | random integer | 1.11 | \(6.2 \times 10^{-8}\) | \(10^5\) to \(10^8\) | 0.024 s | 0.26 s | 3.9 s |
| 1 | random real | 1.12 | \(5.7 \times 10^{-8}\) | \(10^5\) to \(10^8\) | 0.024 s | 0.28 s | 4.2 s |
| 2 | assignment | 1.40 | \(6.8 \times 10^{-8}\) | \(10^5\) to \(3 \times 10^7\) | 0.84 s | 12.5 s | 383 s |
| 2 | random integer | 1.26 | \(5.9 \times 10^{-7}\) | \(10^5\) to \(3 \times 10^7\) | 1.2 s | 21.5 s | 404 s |
| 2 | random real | 1.07 | \(2.6 \times 10^{-6}\) | \(10^5\) to \(10^8\) | 0.68 s | 5.9 s | 72 s |
| 3 | assignment | 1.16 | \(9.5 \times 10^{-7}\) | \(10^5\) to \(3 \times 10^7\) | 0.66 s | 8.6 s | 116 s |
| 3 | random integer | 1.17 | \(3.1 \times 10^{-6}\) | \(10^5\) to \(3 \times 10^7\) | 2.2 s | 29 s | 431 s |
| 3 | random real | 1.08 | \(5.0 \times 10^{-6}\) | \(10^5\) to \(10^8\) | 1.6 s | 12.1 s | 110 s |
| 4 | assignment | 1.32 | \(2.2 \times 10^{-7}\) | \(3 \times 10^4\) to \(3 \times 10^7\) | 0.91 s | 15 s | 303 s |
| 4 | random integer | 1.15 | \(1.1 \times 10^{-5}\) | \(3 \times 10^4\) to \(10^7\) | 6.1 s | 92 s | 1 300 s |
| 4 | random real | 1.03 | \(3.5 \times 10^{-5}\) | \(3 \times 10^4\) to \(3 \times 10^7\) | 5.0 s | 47 s | 403 s |

The exponent of a single fit hides a curvature. Measured decade by decade,
from \(10^5\) to \(10^6\) points and from \(10^6\) to \(10^7\):

| Dimension | Masses | \(10^5 \to 10^6\) | \(10^6 \to 10^7\) |
| ---: | --- | ---: | ---: |
| 1 | assignment | 1.02 | 1.13 |
| 1 | random integer | 1.04 | 1.18 |
| 1 | random real | 1.06 | 1.18 |
| 2 | assignment | 1.17 | 1.49 |
| 2 | random integer | 1.25 | 1.27 |
| 2 | random real | 0.94 | 1.09 |
| 3 | assignment | 1.11 | 1.13 |
| 3 | random integer | 1.13 | 1.17 |
| 3 | random real | 0.88 | 0.96 |
| 4 | assignment | 1.22 | 1.31 |
| 4 | random integer | 1.18 | 1.15 |
| 4 | random real | 0.98 | 0.93 |

- **On the line** the closed form is a sort: the time is linear, plus the
  logarithm of the sort. Below a million points the threads are not all
  busy, which flattens the first decade.
- **General masses** (random real numbers) scale linearly up to ten
  million points in dimensions 2 to 4: ten times more points cost ten times
  more. The last decade, up to a hundred million points, is steeper:
  \(n^{1.2}\) in the plane (20 minutes), \(n^{1.6}\) in space (79 minutes).
- **Random integer masses in 1.0.0** scale like \(n^{1.15}\) to
  \(n^{1.25}\) in dimensions 2 to 4: their optimal plans are degenerate, which
  the simplex handles poorly (see [Three families of masses](#three-families-of-masses)).
- **Assignments** are the fastest family in space and in dimension 4, thanks
  to the auction. In the plane they are the steepest: from \(10^6\) to
  \(10^7\) points their time grows like \(n^{1.5}\), and thirty million points
  take 44 minutes. The auction on the levels of the multiscale start is the
  sequential part of the solve, and its share grows with the size.

<figure markdown>
![Time against the number of points, one panel per dimension](perf/size-grid-light.png#only-light)
![Time against the number of points, one panel per dimension](perf/size-grid-dark.png#only-dark)
<figcaption>Time of a solve against the number of points per cloud, 192
threads, median of the seeds, log-log scale. The dashed lines are the slopes
<em>n</em> and <em>n</em><sup>2</sup>; the fitted exponent α of each curve,
from the 1.0.0 table above, is in the corner. The purple series shows the
perturbed integer simplex on EPYC 9654 at the measured sizes.</figcaption>
</figure>

## Protocol

- Machines for the 1.0.0 campaign: nodes with two AMD EPYC 9655 (Zen 5, \(2 \times 96\) cores),
  deblais 1.0.0. The scaling with the threads was measured earlier, with
  deblais 0.3, on nodes with two AMD EPYC 9654 (Zen 4, \(2 \times 96\)
  cores), where the same solves take a quarter to a third more time. 192
  threads unless stated otherwise.
- Build: GCC 14.2, `-O3 -march=native -fopenmp`, GNU OpenMP runtime.
- Threads pinned: `OMP_PLACES=cores OMP_PROC_BIND=spread`
  (see [Thread placement](#thread-placement)).
- Data: points drawn uniformly in the unit cube \([0, 1]^d\), \(n\) sources
  against \(n\) targets.
- Automatic mode: the only argument is the number of threads.
- Three random instances (seeds) per point up to 300 000 points, two at one
  and three million, one beyond; the curves show the median. Each family
  stops at the first size predicted, or measured, over two hours. On a quiet node the times vary by a few percent from one run to the
  next, and by 10 to 20 % from one instance to the next.

Everything is reproducible with the benchmark built by the examples:

```bash
cmake -B build -DDEBLAIS_BUILD_EXAMPLES=ON -DDEBLAIS_NATIVE=ON && cmake --build build
export OMP_PLACES=cores OMP_PROC_BIND=spread
./build/examples/deblais_bench --dim=2 --n=1e6 --masses=random --seed=1
```

## Three families of masses

The masses change the problem more than the size does.

- **Assignment** (uniform masses, `--masses=uniform`): every point carries the
  same mass, the plan is a permutation. The flows are integers (0 or 1).
- **Random integer masses** (`--masses=integer`): integers drawn uniformly,
  balanced between the two clouds. The flows are integers.
- **Random real masses** (`--masses=random`): real numbers drawn uniformly in
  \((0.1, 1.1)\) and normalized. The flows are real numbers.

Many integer partial sums tie, so the simplex can pivot without moving
mass. The perturbed simplex reduces these degenerate pivots. Assignments
use an auction on the multiscale levels. [Integer and real flows](concepts.md#integer-and-real-flows)

Dimension 2, 192 threads, median of the seeds, in seconds. The perturbed
column uses EPYC 9654. The other columns use the 1.0.0 campaign on EPYC 9655.

| Points per cloud | Assignment | Random integer masses | Random real masses | Integer with perturbation |
| ---: | ---: | ---: | ---: | ---: |
| 10 000 | 0.10 | 0.14 | 0.12 |  |
| 100 000 | 0.84 | 1.22 | 0.68 |  |
| 1 000 000 | 12.5 | 21.5 | 5.9 | 7.32 |
| 3 000 000 | 54 | 89 | 18.6 |  |
| 10 000 000 | 383 | 404 | 72 | 85.35 |
| 30 000 000 | 2 630 | 1 630 | 219 |  |
| 100 000 000 | | | 1 204 |  |

Rectangular problems follow the larger side: 100 000 sources against
1 000 000 targets with random masses take 3.7 s.

## Dimension

The pricing passes prune the pairs with bounding boxes of points that are
consecutive along a Hilbert curve. The pruning weakens as the dimension
grows, and the plans of the multiscale start are further from the optimum.

In high dimensions, the geometric simplex shows nearly quadratic runtime
in the number of points per cloud. At fixed dimension 10,000, we timed the
simplex with squared Euclidean costs on two independent uniform clouds of
\(n\) points each. Across five sizes from 1,000 to 10,000 points, the fitted
runtime grew as \(n^{2.04}\) for assignment and \(n^{1.97}\) for random real
masses. Each fit uses median timings over three seeds on 16 CPU cores with
the simplex method forced. [Benchmark and timings](https://github.com/keckj/deblais/tree/main/reports/d10000-simplex)

The same instance generator in every dimension (uniform points in the unit
cube), 192 threads:

| Masses | Points per cloud | Dimension 2 | Dimension 3 | Dimension 4 |
| --- | ---: | ---: | ---: | ---: |
| assignment | 10 000 | 0.10 s | 0.095 s | 0.13 s |
| | 100 000 | 0.84 s | 0.66 s | 0.91 s |
| | 1 000 000 | 12.5 s | 8.6 s | 15 s |
| | 10 000 000 | 383 s | 116 s | 303 s |
| random integer (1.0.0) | 10 000 | 0.14 s | 0.22 s | 0.34 s |
| | 100 000 | 1.2 s | 2.2 s | 6.1 s |
| | 1 000 000 | 21.5 s | 29 s | 92 s |
| | 10 000 000 | 404 s | 431 s | 1 300 s |
| random integer (perturbed, EPYC 9654) | 1 000 000 | 7.32 s | 15.02 s | 66.98 s |
| | 10 000 000 | 85.35 s | 133.38 s | — |
| random real | 10 000 | 0.12 s | 0.21 s | 0.32 s |
| | 100 000 | 0.68 s | 1.6 s | 5.0 s |
| | 1 000 000 | 5.9 s | 12.1 s | 47 s |
| | 10 000 000 | 72 s | 110 s | 403 s |

Up to ten million points the exponent hardly moves with the dimension, the
constant does: with random masses, a solve costs up to twice as much in
space as in the plane, and dimension 4 costs again three to four times more.
Assignments are the exception: thanks to the auction, they are cheaper in
space than in the plane. Thirty million points take 9 minutes in space for
an assignment or random real masses, 38 minutes with the 1.0.0 integer solver;
in dimension 4, 45 minutes for an assignment and 51 minutes with random real
masses. A hundred million points with random real masses take 79 minutes in
space.

## The line

In dimension 1 the automatic mode uses the closed form: two sorts and a
linear pass. There is no simplex, and the masses only change the linear pass.

| Points per cloud | Assignment | Random integer masses | Random real masses |
| ---: | ---: | ---: | ---: |
| 1 000 000 | 0.15 s | 0.26 s | 0.28 s |
| 10 000 000 | 2.0 s | 3.9 s | 4.2 s |
| 100 000 000 | 26 s | 48 s | 53 s |

192 threads. On one thread (deblais 0.3, EPYC 9654), a hundred million
points took 59 s for an assignment and 88 s with random integer masses.

The parallel sort gains a factor of two at most: the line is bound by the
memory bandwidth.

## Threads

<figure markdown>
![Time against the number of threads, dimension 2](perf/threads-light.png#only-light)
![Time against the number of threads, dimension 2](perf/threads-dark.png#only-dark)
<figcaption>Historical thread scaling (deblais 0.3, before integer mass perturbation), dimension 2, one and ten
million points per cloud. The dashed line is the linear speed-up from the
first point of the random real masses.</figcaption>
</figure>

The speed-up is real but far from linear. The sweeps of the domain
decomposition and the pricing passes run in parallel; the pivots of the
simplex inside a subdomain and the bids of the auction do not, and they set
the floor. With random real masses the time keeps going down up to 192
threads; on integer masses, past 32 threads there is little left to gain, and
at a million points the assignment is even a little slower on 192 threads
than on 32. On 4 threads, a million points with random real masses take
22 s, and ten million 343 s.

Sixteen cores get most of it. At a million points they run 4 to 6 times
faster than one thread and save more than 95 % of the time that 192 threads
save, for the three families of masses. At ten million points they still
save 90 % of it with random real masses.

The assignment is the exception. With uniform masses the solve starts with
an auction whose bids run on one thread, so the assignment gains the least
from the threads: 4 times faster on 192 threads than on one at a million
points, against 8.5 times with random real masses. And at ten million points
16 cores save only 76 % of what 192 save (528 s against 280 s): large
assignments are the problems that use a whole node.

## Thread placement

Pin the threads. On the machine above, the same solves without pinning
(`OMP_PROC_BIND=false`) are up to twice slower:

| Problem (dimension 2, 192 threads) | Pinned | Not pinned |
| --- | ---: | ---: |
| 100 000, uniform masses | 0.75 s | 1.4 - 1.7 s |
| 1 000 000, random masses | 5.7 - 6.2 s | 10.2 - 10.7 s |
| 1 000 000, uniform masses | 10.4 - 10.9 s | 12.4 - 14.0 s |

```bash
export OMP_PLACES=cores OMP_PROC_BIND=spread
```

The variables are read when the OpenMP runtime starts: in Python, set them
before the first import of `deblais` or `torch`.

The domain decomposition opens nested parallel regions, and deblais is
tuned for the GNU OpenMP runtime (libgomp). Run on the LLVM runtime (libomp),
the solver was measured more than ten times slower at ten million points.
The Python package always uses libgomp, the one shipped with PyTorch when
PyTorch is installed (see [Getting started](getting-started.md)).

## Clustered clouds

All the measurements above draw the points uniformly in a cube. The
multiscale start and the domain decomposition work best when the optimal
plan moves every point a short distance, which is the case between two
samples of the same density. When the two clouds have different shapes, or
when the points gather in clusters separated by empty regions, the plan moves
mass far away, across many subdomains, and the final simplex has much more
work.

Assignment problems (uniform masses, a million points against a million,
16 threads of an AMD EPYC 9654, median of the seeds) show how much the shape
counts, at the same size:

| Clouds | 2D | 3D |
| --- | ---: | ---: |
| uniform against uniform | 13 s | 10 s |
| Gaussian against uniform | 300 s (20 s with `reverse_bids`) | 70 s (50 s with `reverse_bids`) |
| 20 clusters against 20 clusters | 400 s | 830 to 1 090 s |
| folded curve or sheets against elongated clusters | 420 s | 340 s |

The "Gaussian against uniform" row is a cloud concentrated against a spread out
one. With forward bids only, the auction starts price wars: many sources want
the few targets of the center. `reverse_bids=True` lets the targets bid for
the sources too, and in the plane the solve goes from 300 s to 20 s. On
clusters and folded curves the failing auctions last longer and the solve can
take two to three times longer, so the option is off by default and `tune`
tries it.

On assignments of clustered clouds the auction can also start a price war:
deblais detects it, gives the problem back to the simplex and, once three
auctions failed and the failures exceed 5 % of the auctions started, turns the
auction off for the rest of the solve. The subdomains of
the decomposition run in parallel, so several of them may fail before the
auction is turned off: on 4 096 points drawn from a Gaussian against 4 096
points in eight blobs on a circle, `auction=False` brings the time down from
0.54 s to 0.25 s (0.05 s between two uniform clouds of the same size). When the
same kind of problem is solved many times, in a training loop for instance,
let [`tune`](automatic-mode.md) measure `auction` and `reverse_bids`.

## Memory

The geometric solver computes costs on demand. Its memory is linear in the
number of points: the coordinates, a pool of a few arcs per source, the
spanning tree of the simplex and the plans of the multiscale levels.

Dense float64 input takes an additional `8 * n * m` bytes. In 10,000
dimensions with 10,000 points per side on 16 EPYC 9655 cores, precomputing
the matrix with OpenBLAS and solving took 2.51 s for assignment and 2.61 s
for real masses (medians over three seeds, including matrix construction).
The matrix occupied 800 MB. [CPU benchmark and measurements](https://github.com/keckj/deblais/tree/main/reports/matrix-d10000)

The [CUDA example](dense-costs.md) builds the same kind of matrix on a GPU.
[Sparse input](sparse-costs.md) stores one price and column index per allowed
route, plus row offsets. A [JIT kernel](symbolic-costs.md) computes costs
in blocks and visits all pairs at least once.
