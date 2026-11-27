# Performance

All the times below are wall times of a complete `solve()`: validation of the
input, ordering of the points, multiscale start, final simplex, and the last
pricing pass over all the pairs that certifies the optimum. Every run ended
with the status `optimal`.

## Protocol

- Machine: one node with two AMD EPYC 9655 (\(2 \times 96\) cores), 192 threads unless
  stated otherwise.
- Build: GCC 14.2, `-O3 -march=native -fopenmp`, GNU OpenMP runtime.
- Threads pinned: `OMP_PLACES=cores OMP_PROC_BIND=spread`
  (see [Thread placement](#thread-placement)).
- Data: points drawn uniformly in the unit cube \([0, 1]^d\), \(n\) sources
  against \(n\) targets. *Uniform masses* is the assignment problem; *random
  masses* are drawn uniformly in \((0.1, 1.1)\) and normalized.
- Automatic mode: the only argument is the number of threads.
- Single runs. On a quiet node the times vary by a few percent from one run
  to the next, and by 10 to 20 % from one random instance to the next.

Everything is reproducible with the benchmark built by the examples:

```bash
cmake -B build -DDEBLAIS_BUILD_EXAMPLES=ON -DDEBLAIS_NATIVE=ON && cmake --build build
export OMP_PLACES=cores OMP_PROC_BIND=spread
./build/examples/deblais_bench --dim=2 --n=1e6 --masses=random --seed=1
```

## Size

Dimension 2, 192 threads, in seconds. Two seeds where two values are given.

| Points per cloud | Random masses | Uniform masses (assignment) |
| ---: | ---: | ---: |
| 10 000 | 0.12 - 0.13 | 0.10 - 0.13 |
| 100 000 | 0.68 - 0.72 | 0.75 - 0.79 |
| 1 000 000 | 5.7 - 6.2 | 10.4 - 10.9 |
| 3 000 000 | 22.3 | 62.0 (*) |
| 10 000 000 | 62.2 - 71.4 | 291 (*) |

(*) measured without pinning the threads.

With general masses the time grows a little faster than linearly: ten times
more points cost about ten times more, up to ten million points.

The assignment problem is harder. Its optimal plans are highly degenerate,
which the simplex handles poorly, so the levels of the multiscale start are
solved by an auction instead (see [Concepts](concepts.md)). The auction is
sequential, and its share grows with the size: at ten million points an
assignment takes four times longer than a problem with general masses.

Rectangular problems follow the larger side: 100 000 sources against
1 000 000 targets with random masses take 3.7 s.

## Dimension

192 threads, in seconds.

| Dimension | Points per cloud | Random masses | Uniform masses |
| ---: | ---: | ---: | ---: |
| 2 | 100 000 | 0.72 | 0.75 |
| 3 | 100 000 | 1.45 | 0.86 |
| 4 | 100 000 | 3.96 | |
| 2 | 1 000 000 | 6.1 | 10.9 |
| 3 | 1 000 000 | 11.7 | 10.9 |

The pricing passes prune the pairs with bounding boxes of points that are
consecutive along a Hilbert curve. The pruning weakens as the dimension
grows, and the plans of the multiscale start are further from the optimum:
deblais is built for dimensions 2 to 4. Beyond, expect the cost to drift
towards that of a dense solver.

## The line

In dimension 1 the automatic mode uses the closed form: two sorts and a
linear pass.

| Points per cloud | Masses | Time |
| ---: | --- | ---: |
| 10 000 000 | random | 4.2 s |
| 100 000 000 | uniform | 25.7 s |

## Threads

One million points per cloud, dimension 2, seed 1, in seconds.

| Threads | Random masses | Uniform masses |
| ---: | ---: | ---: |
| 1 | 48.3 | |
| 8 | 10.6 | 12.9 |
| 32 | 6.7 | 9.4 |
| 96 | 6.0 | 9.1 |
| 192 | 6.1 | 10.9 |

The speed-up is real but far from linear: 4.6 on 8 threads, 8 on 96. The
sweeps of the domain decomposition and the pricing passes run in parallel;
the pivots of the simplex and the bids of the auction do not, and they set
the floor. Past 32 threads there is little left to gain at this size. On 8
threads, a million points take 10 to 13 seconds.

## Methods

100 000 points per cloud, dimension 2, uniform masses, 192 threads. The three
methods return the same cost, to all the printed digits.

| Method | Time | Pivots of the final simplex |
| --- | ---: | ---: |
| `decomposition` (automatic choice) | 1.4 s | 4 300 |
| `multiscale` | 18.7 s | 1 175 000 |
| `simplex` | 116.7 s | 7 356 000 |

These three runs were not pinned (see below); pinned, the first one takes
0.75 s.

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

## Memory

The cost matrix is never stored. The memory of a solve is linear in the
number of points: the coordinates, a pool of a few arcs per source, the
spanning tree of the simplex and the plans of the multiscale levels.
