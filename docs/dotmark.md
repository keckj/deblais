# DOTmark

[DOTmark](https://arxiv.org/abs/1610.03368) (Schrieber, Schuhmacher and
Gottschlich, 2017) is the reference benchmark of exact optimal transport
between images. It has ten classes of ten grayscale images, from white noise
and Gaussian random fields to shapes, microscopy and classic photographs, at
five resolutions from 32 × 32 to 512 × 512 pixels. The ten images of a class
form 45 pairs, so there are 450 problems per resolution and 2 250 in all.

deblais solved all 2 250 problems, on 1 and on 16 threads, on a laptop. All
4 500 solves returned an optimal plan.

| | |
| --- | --- |
| Problems solved | 2 250 out of 2 250, all `optimal` |
| 512 × 512, median over the 450 pairs | 17 s on 1 thread, 5.9 s on 16 threads |
| 512 × 512, slowest pair | 54 s on 1 thread, 41 s on 16 threads (Shapes) |
| Peak memory | 1.0 GB at 512 × 512 |
| Total solve time | 3.5 hours for the 4 500 solves |

## Protocol

- **Machine.** A laptop with an Intel Core Ultra 9 185H (16 cores: 6
  performance, 8 efficient and 2 low-power) and 69 GB of memory. The
  runs are pinned: one CPU for the single-thread runs, 16 for the others.
- **Problems.** The official integer counts of the DOTmark 1.0 archive,
  normalized to mass one, on a square grid of step 1/n. The cost is the
  squared Euclidean distance (no factor 1/2).
- **Call.** `deblais.solve_grid(a, b, spacing=1/n, threads=t)` from the PyPI
  wheel of deblais 1.0.0, in the automatic mode. The images are passed as
  they are, empty pixels included. The time is the wall time of the call,
  from the two arrays to the sparse plan, measured once per problem. The
  Python layer adds about 0.2 ms.
- **Checks.** Each plan is checked against the input: marginal error below
  5e-15 and no negative mass. The costs of the other exact solvers agree with
  deblais to 1e-13 or better.

## Time against resolution

Each dot is one of the 4 500 solves, and the black bar is the median of the
450 pairs of a resolution.

![Time of deblais on the 2 250 DOTmark problems against resolution, 1 and 16 threads](perf/dotmark-deblais-light.png#only-light)
![Time of deblais on the 2 250 DOTmark problems against resolution, 1 and 16 threads](perf/dotmark-deblais-dark.png#only-dark)

- From 128 × 128 to 512 × 512, the median grows like the number of pixels to
  the power 1.26 on 1 thread and 1.14 on 16 threads.
- 16 threads gain a factor of 2 at 128 × 128 and 3 at 512 × 512. At
  32 × 32 the problems are too small to share: starting the threads costs
  more than they save, and one thread is faster (17 ms against 32 ms).
- The classes are close to each other. At every resolution, the median of
  the slowest class is at most 2.9 times that of the fastest, and in every
  class but Shapes the slowest pair takes at most 2.6 times the median.
- Shapes, white shapes on a black background, has the cheapest median and the
  most expensive pairs: at 512 × 512 on 1 thread, three pairs take 39 to
  54 s, against 11 s for the median of the class. The images are mostly
  empty, and the mass of one shape has to travel across the empty space to
  another.

Per class, each box gathers the 45 pairs: it spans the middle half, the bar
is the median, the whiskers reach 1.5 times the box and the dots are the
pairs beyond. Each resolution has its own time scale.

![Time of deblais per class and resolution, 1 and 16 threads](perf/dotmark-classes-light.png#only-light)
![Time of deblais per class and resolution, 1 and 16 threads](perf/dotmark-classes-dark.png#only-dark)

Median time per class, in seconds:

| Class | 32² | 64² | 128² | 256² | 512² |
| --- | ---: | ---: | ---: | ---: | ---: |
| CauchyDensity | 0.019 / 0.035 | 0.11 / 0.10 | 0.55 / 0.26 | 3.3 / 1.3 | 21 / 6.9 |
| ClassicImages | 0.016 / 0.034 | 0.10 / 0.095 | 0.50 / 0.24 | 2.9 / 1.1 | 17 / 5.4 |
| GRFmoderate | 0.018 / 0.034 | 0.10 / 0.092 | 0.52 / 0.25 | 2.9 / 1.1 | 17 / 5.7 |
| GRFrough | 0.014 / 0.030 | 0.089 / 0.086 | 0.47 / 0.24 | 2.6 / 1.0 | 15 / 5.2 |
| GRFsmooth | 0.019 / 0.035 | 0.11 / 0.10 | 0.55 / 0.27 | 3.2 / 1.2 | 19 / 6.3 |
| LogGRF | 0.021 / 0.039 | 0.11 / 0.11 | 0.60 / 0.32 | 3.3 / 1.3 | 21 / 7.4 |
| LogitGRF | 0.019 / 0.037 | 0.11 / 0.10 | 0.58 / 0.28 | 3.5 / 1.5 | 21 / 7.6 |
| MicroscopyImages | 0.015 / 0.033 | 0.040 / 0.063 | 0.30 / 0.20 | 1.8 / 0.74 | 10 / 3.3 |
| Shapes | 0.009 / 0.024 | 0.056 / 0.071 | 0.29 / 0.18 | 1.9 / 0.78 | 11 / 3.8 |
| WhiteNoise | 0.012 / 0.025 | 0.069 / 0.074 | 0.35 / 0.21 | 2.1 / 0.93 | 13 / 6.0 |
| **slowest pair** | 0.028 / 0.058 | 0.17 / 0.15 | 0.96 / 0.51 | 6.3 / 4.8 | 54 / 41 |

Each cell reads "1 thread / 16 threads".

## Other solvers

The other solvers were run on a subset: the first pair of each class (images
1 and 2) at 32 × 32, and the first pair of five classes (WhiteNoise, Shapes,
ClassicImages, CauchyDensity, GRFmoderate) at the larger resolutions, while
they fit in memory. Each ran on the same laptop with the same masks as
deblais, and the faster of its 1- and 16-thread runs is kept. The GPU solvers
ran on an NVIDIA RTX 5090 on another machine.

| Solver | Kind | Largest resolution solved | Error on the cost |
| --- | --- | --- | --- |
| deblais 1.0.0 | exact, network simplex, multiscale | 512 × 512 | optimal |
| [GridOT](https://github.com/johannesrauch/GridOT) | exact, shielding and network simplex on grids | 512 × 512 | 1e-14 |
| [MatryoshkaIIO](https://github.com/robertobarg/MatryoshkaIIO) | exact, [Iterated Inside Out](https://doi.org/10.1287/ijoc.2024.0642), multiscale | 128 × 128 | 1e-13 |
| [network_simplex](https://github.com/nbonneel/network_simplex) (POT's `ot.emd`) | exact, dense network simplex | 256 × 256 (one pair) | 1e-15 |
| shielding, [R transport](https://cran.r-project.org/package=transport) | shielding, masses adjusted by the interface | 128 × 128 | 1e-8 to 1e-5 |
| [HALO](https://github.com/WenzhouXia/HALO), GPU | [hierarchical restricted problems](https://openreview.net/pdf/9c0d764002ebb8407c59bc276520f79df76aa587.pdf), sparse plan | 512 × 512 | 1e-5 to 3e-3 |
| [HOT](https://github.com/PolyU-IOR/HOT), GPU | [Halpern iterations](https://doi.org/10.1109/TPAMI.2025.3564353) on reduced flows, plan recovered | 128 × 128 (shown) | 5e-3 to 4 |
| [BSP-OT](https://github.com/baptiste-genest/BSP-OT) | coupling from [random binary space partitions](https://doi.org/10.1145/3763281) | 512 × 512 | 0.2 to 3 (20 % to 300 %) |

The error is relative to the optimal cost found by deblais. network_simplex
stores the cost matrix: 34 GB at 256 × 256, which failed on all but one pair,
and 550 GB at 512 × 512, beyond the 60 GB limit. MatryoshkaIIO and the R
shielding ran out of memory at 256 × 256.

The figure follows one pair, images 1 and 2 of WhiteNoise, the only pair that
every solver ran at every resolution it reached.

![Time of each solver on the pair 1-2 of WhiteNoise against resolution](perf/dotmark-solvers-light.png#only-light)
![Time of each solver on the pair 1-2 of WhiteNoise against resolution](perf/dotmark-solvers-dark.png#only-dark)

- Among the exact solvers, GridOT is the fastest up to 64 × 64 (6 ms against
  10 ms at 32 × 32), deblais is faster from 128 × 128 on: 12 times on 1
  thread and 24 times on 16 threads at 512 × 512 (14 s and 7.2 s against
  176 s).
- At 128 × 128, deblais on 1 thread is 10 times faster than MatryoshkaIIO and
  470 times faster than network_simplex.
- HALO on the RTX 5090 takes 28 s at 512 × 512, four times the 7.2 s of
  deblais on the laptop, for a cost within 3e-3 of the optimum.
- BSP-OT is the fastest by far, 0.17 s at 512 × 512, but its coupling costs
  about three times the optimum on WhiteNoise.

The same pair, time against accuracy: the exact solvers sit in the left band,
the approximate ones further right the less accurate they are.

![Time against relative error on the cost for each solver, pair 1-2 of WhiteNoise at 128 × 128 and 512 × 512](perf/dotmark-tradeoff-light.png#only-light)
![Time against relative error on the cost for each solver, pair 1-2 of WhiteNoise at 128 × 128 and 512 × 512](perf/dotmark-tradeoff-dark.png#only-dark)

The six problems of the official subset, at 256 and 512 pixels per side
(time, then relative error on the cost when the result is not exact):

| Pair 1-2 | deblais, 1 thread | deblais, 16 threads | GridOT | network_simplex | HALO (GPU) | BSP-OT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WhiteNoise 256² | 2.3 s | 0.99 s | 10 s | out of memory | 6.2 s (2e-3) | 0.041 s (2) |
| WhiteNoise 512² | 14 s | 7.2 s | 176 s | out of memory | 28 s (3e-3) | 0.17 s (3) |
| Shapes 256² | 2.1 s | 0.69 s | 3.4 s | 544 s | 2.4 s (4e-6) | 0.028 s (7e-4) |
| Shapes 512² | 15 s | 4.4 s | 50 s | out of memory | 12 s (4e-5) | 0.11 s (2e-4) |
| ClassicImages 256² | 3.2 s | 1.3 s | 10 s | out of memory | 3.9 s (2e-4) | 0.040 s (0.2) |
| ClassicImages 512² | 19 s | 8.1 s | 197 s | out of memory | 16 s (8e-6) | 0.17 s (0.5) |

Notes on the comparison:

- The times of the external programs include their launch and the writing
  of the plan to a file, which weighs on the smallest problems.
- HOT is shown up to 128 × 128 only. Above, its own plan recovery is dense
  in the number of pixels squared and does not fit in memory; the benchmark
  had to replace it, and these results are left out.
- The GPU and the laptop are different machines: the comparison says how
  long each takes on hardware one would use for it, not which algorithm does
  less work.

## Data

Every measurement of this page, one solve per line:

- [dotmark-cpu.csv](data/dotmark-cpu.csv): the 4 500 solves of deblais and
  the runs of the other CPU solvers on the laptop, failures included;
- [dotmark-gpu.csv](data/dotmark-gpu.csv): HALO and HOT on the RTX 5090
  (HOT up to 128 × 128).

`first` and `second` are the numbers of the two images in the DOTmark
archive (1001 to 1010), `n` the number of pixels per side. `cost` is the
transport cost on the grid of step 1/n, `relative_cost_error` its distance to
the optimal cost found by deblais, `marginal_error_max` the largest error on
a pixel mass, and `note` the reason of a failure.
