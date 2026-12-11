# Performance

The comparison with network_simplex and POT measured deblais 1.2.3 on 42 planar instances: 294 timed calls and 84 more deblais calls for its peak memory, each of which returned an optimal plan. [Per-call data](data/comparison-1.2.3.csv)

The deblais 1.2.3 campaign measured 299 size-sweep timings and 32 deblais timings on the test case of network_simplex, up to 100 million points per cloud. Every completed deblais run reported an optimal plan. One call was stopped at 100 million points, after 30 hours: the 4D integer masses case of the size sweep. The CSV also records the 14 calls of network_simplex on this test case, each with the status that it reported, and the peak resident memory of every call. [Per-run data](data/point-clouds-1.2.3.csv)

!!! warning "The geometry of the clouds matters as much as their size"
    Unless stated otherwise, the points are drawn uniformly in a cube: the
    optimal plan moves every point a short distance, which is the best case
    of the multiscale start and of the domain decomposition. Clouds in
    clusters separated by empty regions, or two clouds of different shapes,
    make the plan move mass far away, and can take from 20 to more than 100 times longer at
    the same size (see [Clustered clouds](#clustered-clouds)).

## Against network_simplex and POT

deblais started from the network simplex of Nicolas Bonneel,
[network_simplex](https://github.com/nbonneel/network_simplex), the solver
behind `ot.emd` in [POT](https://pythonot.github.io). That solver stores the
cost of every pair of points, and its search for the entering arc is
parallelized with OpenMP. POT also has a lazy variant of it,
`ot.solve_sample(..., lazy=True)`, which computes the costs from the
coordinates instead of storing them and runs on one thread.

The three solvers ran on the same 42 instances: \(n\) points per cloud drawn
uniformly in \([0, 100)^2\), squared Euclidean costs, random nonuniform
masses, seven sizes, three seeds and two families. In the first family the
two clouds are independent. In the second both measures sit on the same
\(n\) points, as in the `main.cpp` of network_simplex. The masses of a cloud
are integers that sum to \(2^{40}\), scaled by \(2^{-40}\), so the two
totals are equal exactly.

Each call ran alone on a node with two AMD EPYC 9655 and 810 GB of memory.
network_simplex and deblais were compiled in the job by g++ 14.2 with
`-O3 -march=native -fopenmp`. network_simplex is timed on `run()` only, as in
its `main.cpp`: building its graph and its costs, a median of 92.4 s at
100,000 points, is left out. deblais is timed on the whole `solve()`. POT
0.9.7 is the PyPI wheel on CPython 3.13, called as
`ot.solve_sample(x, y, a, b, metric='sqeuclidean', lazy=True, max_iter=10**15)`
and timed on this call alone. Each time below is the median of the three
seeds. On every instance the costs of the three solvers agree to within
3e-14 relatively.

### Two independent clouds

| Points per cloud | network_simplex, 1 thread | network_simplex, 16 threads | POT lazy, 1 thread | deblais 1.2.3, 1 thread | deblais 1.2.3, 16 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.0441 s | 0.0983 s | 0.147 s | 0.0136 s | 0.0136 s |
| 2,000 | 0.206 s | 0.299 s | 0.653 s | 0.0353 s | 0.0356 s |
| 5,000 | 1.28 s | 1.19 s | 3.87 s | 0.101 s | 0.0558 s |
| 10,000 | 5.99 s | 4.64 s | 17.6 s | 0.227 s | 0.0885 s |
| 20,000 | 26.6 s | 21.1 s | 75.0 s | 0.493 s | 0.154 s |
| 50,000 | 237 s | 187 s | 555 s | 1.50 s | 0.344 s |
| 100,000 | 1,298 s | 770 s | 2,500 s | 3.25 s | 0.662 s |

At 100,000 points per cloud on one thread, network_simplex took 399 times as
long as deblais and the lazy solver of POT more than 750 times as long.
Between 20,000 and 100,000 points the time of network_simplex grows as
\(n^{2.42}\), that of POT as \(n^{2.18}\) and that of deblais as
\(n^{1.17}\).

<figure markdown>
![Time of network_simplex, POT and deblais against the number of points](perf/comparison-light.png#only-light)
![Time of network_simplex, POT and deblais against the number of points](perf/comparison-dark.png#only-dark)
<figcaption>Median time of three seeds at each size. Gray shows network_simplex, purple the lazy solver of POT, blue and orange deblais 1.2.3. Circles with solid lines denote one thread, triangles with dashed lines 16, squares POT. The guides show slopes <em>n</em>, <em>n</em>² and <em>n</em>³.</figcaption>
</figure>

### The same points on both sides

| Points per cloud | network_simplex, 1 thread | network_simplex, 16 threads | POT lazy, 1 thread | deblais 1.2.3, 1 thread | deblais 1.2.3, 16 threads |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.0395 s | 0.0839 s | 0.117 s | 0.0139 s | 0.0127 s |
| 2,000 | 0.161 s | 0.226 s | 0.479 s | 0.0329 s | 0.0326 s |
| 5,000 | 0.983 s | 0.918 s | 3.26 s | 0.0978 s | 0.0507 s |
| 10,000 | 4.49 s | 3.46 s | 14.3 s | 0.213 s | 0.0799 s |
| 20,000 | 21.8 s | 17.4 s | 65.9 s | 0.478 s | 0.155 s |
| 50,000 | 158 s | 119 s | 405 s | 1.38 s | 0.313 s |
| 100,000 | 1,009 s | 610 s | 1,954 s | 3.15 s | 0.683 s |

The deblais columns of both tables come from the jobs that ran
network_simplex. The jobs that ran POT measured deblais again: from 10,000
points per cloud its medians differ by at most 5%.

### Peak memory

network_simplex keeps 17 bytes per pair of points. The lazy solver of POT
stores no cost, but it keeps the state of every pair on two bits. deblais
uses linear memory. The table gives the largest peak resident memory of the
process over the calls at each size. The POT process includes the Python
interpreter and NumPy.

The deblais peaks come from a separate pass on the same instances, in which
a small launcher starts the program. Linux carries the peak resident memory
of a process across `exec`: started by the Python driver of a timed
campaign, a program reports at least what that driver held, about 16 MB. In
the data file the rows of the campaign `memory` hold these peaks, and the
deblais rows of the two timed campaigns leave `peak_memory_mb` empty. The
kernel of these nodes folds its count of resident pages by batches of
1.6 MB on each processor, and the smallest deblais peaks are low by a few
megabytes.

| Points per cloud | network_simplex | POT lazy | deblais 1.2.3, 1 thread | deblais 1.2.3, 16 threads |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 18.9 MB | 96.6 MB | 4.80 MB | 6.38 MB |
| 2,000 | 70.1 MB | 98.2 MB | 7.96 MB | 7.95 MB |
| 5,000 | 428 MB | 105 MB | 13.6 MB | 25.0 MB |
| 10,000 | 1.70 GB | 127 MB | 23.0 MB | 39.1 MB |
| 20,000 | 6.81 GB | 207 MB | 33.9 MB | 85.1 MB |
| 50,000 | 42.5 GB | 748 MB | 81.4 MB | 210 MB |
| 100,000 | 170 GB | 2.65 GB | 155 MB | 335 MB |

By default POT stops after 100,000 pivots. With that limit, on the first
instance of each family, it returned before optimality at every size from
10,000 points per cloud, with a warning and a cost between 0.64 and 3.9 times
the optimal one. The timed calls raise the limit with `max_iter`.

### Larger sizes

At one million points per cloud network_simplex would need 17 TB for its
pairs and POT 250 GB for its states. deblais 1.2.3 ran the test case of the
`main.cpp` of network_simplex up to 100 million points per cloud on the same
node model: \(n\) points drawn in \([0, 100]^2\) after `srand(0)`, the same
points as sources and targets, random masses.

| Points per cloud | deblais 1.2.3, 1 thread | deblais 1.2.3, 16 threads |
| ---: | ---: | ---: |
| 1,000,000 | 89.2 s | 49.2 s |
| 10,000,000 | 1,192 s | 640 s |
| 50,000,000 | 2.70 h | 1.15 h |
| 100,000,000 | 27.62 h | 4.24 h |

The CSV of that campaign also records a run of network_simplex on this test
case up to 100,000 points. It reported `INFEASIBLE` at 2,000, 10,000, 50,000
and 100,000 points on both thread counts. The test case normalizes the two
mass vectors separately, which can leave unequal totals in binary64, and
network_simplex tests the remaining artificial flow against zero. The
instances of the comparison above have equal totals for that reason.
[Per-run data](data/point-clouds-1.2.3.csv)

## Nonuniform integer masses

Automatic mode breaks ties in nonuniform integer masses and recovers exact
flows for the original problem. The paired benchmark below ran the prototype
with and without the perturbation on the same node (AMD EPYC 9654,
192 pinned threads). Each pair used identical clouds and
masses, returned integer flows and reported the same optimal cost to the
printed precision.

| Points per cloud | Dimension | Integer simplex | With perturbation | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 000 000 | 2 | 24.81 s | 7.32 s | 3.39 × |
| 1 000 000 | 3 | 34.05 s | 15.02 s | 2.27 × |
| 1 000 000 | 4 | 106.52 s | 66.98 s | 1.59 × |
| 10 000 000 | 2 | 500.61 s | 85.35 s | 5.87 × |
| 10 000 000 | 3 | 519.25 s | 133.38 s | 3.89 × |

Times at one million are medians over seeds 1-3, with speedups computed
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

Each exponent is the slope of log wall time against log point count for one family, using the median at each completed size from 100,000 through 100 million points. The 4D integer masses series ends at 30 million points.

| Dimension | Assignment exponent | Integer masses exponent | Real masses exponent |
| --- | ---: | ---: | ---: |
| 1 | 1.09 | 1.12 | 1.06 |
| 2 | 1.58 | 1.32 | 1.26 |
| 3 | 1.38 | 1.26 | 1.19 |
| 4 | 1.45 | 1.08 | 1.20 |

| Points per cloud | Masses | 1D | 2D | 3D | 4D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100,000 | Assignment | 0.0229 s | 0.815 s | 0.655 s | 0.923 s |
| 100,000 | Integer masses | 0.0349 s | 0.681 s | 1.71 s | 5.27 s |
| 100,000 | Real masses | 0.177 s | 0.735 s | 1.72 s | 5.61 s |
| 1,000,000 | Assignment | 0.223 s | 14.2 s | 8.77 s | 14.6 s |
| 1,000,000 | Integer masses | 0.372 s | 9.44 s | 13.6 s | 59.2 s |
| 1,000,000 | Real masses | 1.83 s | 24.2 s | 13.2 s | 52.8 s |
| 10,000,000 | Assignment | 3.16 s | 6.81 min | 114 s | 5.93 min |
| 10,000,000 | Integer masses | 5.80 s | 110 s | 2.48 min | 9.39 min |
| 10,000,000 | Real masses | 23.2 s | 5.13 min | 2.00 min | 7.64 min |
| 100,000,000 | Assignment | 38.7 s | 17.43 h | 4.10 h | 7.20 h |
| 100,000,000 | Integer masses | 68.9 s | 3.69 h | 7.13 h | > 30 h |
| 100,000,000 | Real masses | 4.26 min | 1.08 h | 2.27 h | 14.74 h |

At 100 million points per cloud, the peak resident memory of the size-sweep calls that returned in dimensions 2 to 4 ranged from 181 GB to 244 GB.

<figure markdown>
![Time against the number of points, one panel per dimension](perf/size-grid-light.png#only-light)
![Time against the number of points, one panel per dimension](perf/size-grid-dark.png#only-dark)
<figcaption>Independent uniform clouds on 192 pinned cores. Blue denotes assignment, purple balanced integer masses and green random real masses. The dashed guides show <em>n</em> and <em>n</em>². Each panel gives the fitted exponents from the table above. Each series ends at its largest completed size.</figcaption>
</figure>

## Protocol

The size sweep of December 2026 used the deblais 1.2.3 headers, GCC 14.2.0 and `-O3 -march=native -fopenmp` on five dual-socket AMD EPYC 9655 nodes (192 physical cores each). Jobs 1951283, 1951284 and 1951286 to 1951288 ran it in automatic mode with `OMP_PLACES=cores` and `OMP_PROC_BIND=spread`, and stopped a call that had not returned after 30 hours. Each instance has equally many source and target points, drawn independently in the unit cube.

For the size sweep, each marker uses all three seeds through 300,000 points, both seeds at one and three million, and one seed above three million. Times cover the entire solve, including preprocessing and the terminal optimality checks. The runs on the test case of network_simplex use seed 0, with `OMP_PROC_BIND=close` on 16 threads. The programs, the job script and the raw records are in [`reports/deblais/reproduction/clouds`](https://github.com/keckj/deblais/tree/main/reports/deblais/reproduction/clouds). `python reports/benchmarks-1.2.1/refresh_clouds.py` rebuilds the CSV, the tables and the figure from these records, and `python reports/benchmarks-1.2.1/figures.py --series clouds` redraws the figure from the CSV.

The comparison with network_simplex and POT used the deblais 1.2.3 headers with the same compiler and flags, in jobs 1949738 to 1949741 and 1950905 to 1950910 on the same node model. Sixteen-thread calls set `OMP_PLACES=cores` and `OMP_PROC_BIND=close`. Each call was made once. The programs, the job scripts and the raw records are in [`reports/deblais/reproduction/bonneel`](https://github.com/keckj/deblais/tree/main/reports/deblais/reproduction/bonneel) and [`reports/deblais/reproduction/pot`](https://github.com/keckj/deblais/tree/main/reports/deblais/reproduction/pot). `python reports/benchmarks-1.2.1/refresh_comparison.py` rebuilds the CSV, the tables and the figure from these records.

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

The [cross-dimensional table](#in-short) gives median wall times for the three mass families. In 2D at one million points, the integer case took 9.44 s, assignment 14.2 s and the real-mass case 24.2 s.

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

The [size sweep](#in-short) uses the same coordinate generator across dimensions 1-4. Within each dimension and seed, the three families share the same coordinates.

## The line

In dimension 1 the automatic mode uses the closed form: two sorts and a
linear pass. There is no simplex, and the masses only change the linear pass.

| Points per cloud | Assignment | Integer masses | Real masses |
| --- | ---: | ---: | ---: |
| 1,000,000 | 0.223 s | 0.372 s | 1.83 s |
| 10,000,000 | 3.16 s | 5.80 s | 23.2 s |
| 100,000,000 | 38.7 s | 68.9 s | 4.26 min |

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
route, plus row offsets. A [compiled kernel](symbolic-costs.md) computes costs
in blocks and visits all pairs at least once.
