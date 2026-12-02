# Performance

The deblais 1.2.1 campaign on Cluster has returned 297 of 300 size-sweep timings and 31 of 32 deblais timings for the comparison with network_simplex. Every completed deblais run reported an optimal plan. The four remaining cases have 100 million points per cloud. The December CSV also records the solver statuses from a separate rerun of network_simplex. [Per-run data](data/point-clouds-1.2.1.csv)

!!! warning "The geometry of the clouds matters as much as their size"
    Unless stated otherwise, the points are drawn uniformly in a cube: the
    optimal plan moves every point a short distance, which is the best case
    of the multiscale start and of the domain decomposition. Clouds in
    clusters separated by empty regions, or two clouds of different shapes,
    make the plan move mass far away, and can take 20 to 50 times longer at
    the same size (see [Clustered clouds](#clustered-clouds)).

## Against network_simplex

deblais started from the network simplex of Nicolas Bonneel,
[network_simplex](https://github.com/nbonneel/network_simplex), the solver
behind `ot.emd` in [POT](https://pythonot.github.io). That solver stores the
dense cost matrix, and its search for the entering arc is parallelized with
OpenMP. Both were run on the test case of its `main.cpp`: \(n\) points drawn
in \([0, 100]^2\) after `srand(0)`, the same points as sources and targets,
random masses. network_simplex is timed on `run()` only, as in its
`main.cpp`; deblais on the whole `solve()`. Two AMD EPYC 9655, GCC 14.

| Points per cloud | network_simplex, 1 thread | network_simplex, 16 threads | deblais 1.2.1, 1 thread | deblais 1.2.1, 16 threads |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.039 s | 0.091 s | 0.0389 s | 0.0128 s |
| 2,000 | 0.166 s | 0.212 s | 0.0304 s | 0.0305 s |
| 5,000 | 1.17 s | 1 s | 0.0963 s | 0.051 s |
| 10,000 | 4.37 s | 3.37 s | 0.212 s | 0.0829 s |
| 20,000 | 18.8 s | 14.3 s | 0.456 s | 0.169 s |
| 50,000 | 154 s | 110 s | 1.39 s | 0.301 s |
| 100,000 | 1,385.301 s | 658 s | 3.24 s | 0.635 s |
| 1,000,000 | — | — | 89.7 s | 48.8 s |
| 10,000,000 | — | — | 1,198.447 s | 631 s |
| 50,000,000 | — | — | 2.71 h | 1.10 h |
| 100,000,000 | — | — | Pending | 4.12 h |

The reference series comes from the original Cluster runs of November 28 (jobs 1802196 and 1804926). The December campaign measured deblais 1.2.1 on the same inputs and node model. At 100,000 points, the one-thread wall times were 1,385 s and 3.24 s respectively. The historical reference logs contain timings and reported costs without an independent optimality check. The December rerun reported `INFEASIBLE` at 2,000, 10,000, 50,000 and 100,000 points on both thread counts. [Historical reference data](data/network-simplex-cluster-2026-11-28.csv) · [December timings and solver statuses](data/point-clouds-1.2.1.csv)

<figure markdown>
![Time of network_simplex and deblais against the number of points](perf/comparison-light.png#only-light)
![Time of network_simplex and deblais against the number of points](perf/comparison-dark.png#only-dark)
<figcaption>Wall time on the same 2D instance at each size. Circles denote one thread and triangles denote 16. The gray curves show the historical network_simplex runs. Blue and orange show deblais 1.2.1. The guides show slopes <em>n</em>, <em>n</em>² and <em>n</em>³. Each fitted exponent uses sizes from 10,000 points for network_simplex and 100,000 for deblais.</figcaption>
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

Each exponent is the slope of log wall time against log point count for one family, using the median at each completed size from 100,000 through 100 million points. The 2D assignment and the 4D integer- and real-mass series currently end at 30 million.

| Dimension | Assignment exponent | Integer masses exponent | Real masses exponent |
| --- | ---: | ---: | ---: |
| 1 | 1.09 | 1.12 | 1.06 |
| 2 | 1.41 | 1.30 | 1.26 |
| 3 | 1.40 | 1.25 | 1.21 |
| 4 | 1.46 | 1.07 | 1.01 |

| Points per cloud | Masses | 1D | 2D | 3D | 4D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100,000 | Assignment | 0.0241 s | 0.796 s | 0.679 s | 0.88 s |
| 100,000 | Integer masses | 0.0353 s | 0.684 s | 1.59 s | 5.04 s |
| 100,000 | Real masses | 0.176 s | 0.709 s | 1.62 s | 4.92 s |
| 1,000,000 | Assignment | 0.214 s | 14.3 s | 9.17 s | 15.8 s |
| 1,000,000 | Integer masses | 0.384 s | 9.21 s | 12.9 s | 53.7 s |
| 1,000,000 | Real masses | 1.85 s | 23.9 s | 12.3 s | 47.2 s |
| 10,000,000 | Assignment | 3.18 s | 7.95 min | 117 s | 4.64 min |
| 10,000,000 | Integer masses | 5.81 s | 106 s | 2.35 min | 8.27 min |
| 10,000,000 | Real masses | 23.3 s | 5.07 min | 2.74 min | 6.84 min |
| 100,000,000 | Assignment | 38.7 s | Pending | 5.13 h | 6.90 h |
| 100,000,000 | Integer masses | 69.1 s | 3.30 h | 6.23 h | Pending |
| 100,000,000 | Real masses | 4.26 min | 1.05 h | 2.32 h | Pending |

<figure markdown>
![Time against the number of points, one panel per dimension](perf/size-grid-light.png#only-light)
![Time against the number of points, one panel per dimension](perf/size-grid-dark.png#only-dark)
<figcaption>Independent uniform clouds on 192 pinned cores. Blue denotes assignment, purple balanced integer masses and green random real masses. The dashed guides show <em>n</em> and <em>n</em>². Each panel gives the fitted exponents from the table above. Each series ends at its largest completed size.</figcaption>
</figure>

## Protocol

The December 2026 run used the deblais 1.2.1 headers, GCC 14.2.0 and `-O3 -march=native -fopenmp` on four dual-socket AMD EPYC 9655 nodes (192 physical cores each). Jobs 1838619–1838622 ran the size sweep in automatic mode with `OMP_PLACES=cores` and `OMP_PROC_BIND=spread`. Each instance has equally many source and target points, drawn independently in the unit cube.

For the size sweep, each marker uses all three seeds through 300,000 points, both seeds at one and three million, and one seed above three million. Times cover the entire solve, including preprocessing and the terminal optimality checks. The upstream comparison uses seed 0. To redraw the 1.2.1 size sweep and the comparison using both CSVs, run `python reports/benchmarks-1.2.1/figures.py --series clouds` at the repository root.

To reproduce a size-sweep run:

```bash
cmake -B build -DDEBLAIS_BUILD_EXAMPLES=ON -DDEBLAIS_NATIVE=ON && cmake --build build
export OMP_PLACES=cores OMP_PROC_BIND=spread
./build/examples/deblais_bench --dim=2 --n=1e6 --masses=random --seed=1 --threads=192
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

The [cross-dimensional table](#in-short) gives median wall times for the three mass families. In 2D at one million points, the integer case took 9.21 s, assignment 14.3 s and the real-mass case 23.9 s.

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

The [Cluster size sweep](#in-short) uses the same coordinate generator across dimensions 1–4. Within each dimension and seed, the three families share the same coordinates.

## The line

In dimension 1 the automatic mode uses the closed form: two sorts and a
linear pass. There is no simplex, and the masses only change the linear pass.

| Points per cloud | Assignment | Integer masses | Real masses |
| --- | ---: | ---: | ---: |
| 1,000,000 | 0.214 s | 0.384 s | 1.85 s |
| 10,000,000 | 3.18 s | 5.81 s | 23.3 s |
| 100,000,000 | 38.7 s | 69.1 s | 4.26 min |

Wall times on 192 cores, using the same seeds as the other dimensions.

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
