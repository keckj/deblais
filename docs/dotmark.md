# DOTmark

DOTmark contains ten classes of ten grayscale images. All 45 unordered pairs in each class are available at 32, 64, 128, 256 and 512 pixels per side, giving 450 problems per resolution and 2,250 overall. [Schrieber, Schuhmacher and Gottschlich](https://arxiv.org/abs/1610.03368)

deblais 1.2.2 runs on one and sixteen physical cores of a dual-socket AMD EPYC 9655 node. The campaign completed all 4,500 solves. Both core counts returned validated optimal plans on 2,250 of 2,250 pairs. At 512 × 512 the median across 450 matched pairs is 15.6 s on one core and 3.31 s on sixteen.

## Protocol

Each job holds a whole dual-socket AMD EPYC 9655 node (2 × 96 cores) and runs one solve at a time. A solve is pinned to one or sixteen physical cores of the same NUMA domain, with `OMP_PLACES=cores` and `OMP_PROC_BIND=spread`. The address space of a solve is limited to 90 % of the node memory, and a solve is stopped after 3,600 s. The official integer counts are normalized to unit mass and the transport cost is squared Euclidean distance on a grid with spacing 1/n.

The 1.2.2 wheel runs `deblais.solve_grid(a, b, spacing=1/n, threads=t)` in automatic mode, including empty pixels, in a fresh Python process. Version 1.2.2 fixes a check of 1.2.1 that rejected the plan of two MicroscopyImages pairs at 512 × 512 because of a rounding error of a few ulp, and then rebuilt the same plan in about an hour. All deblais cases were rerun with 1.2.2; the other solvers were not affected. Its wall time covers the solve call. A deblais timing counts only if the solver status is optimal, no mass is negative, the largest marginal error is at most 5 × 10⁻¹⁴ and the cost reconstructed from the arcs agrees with the reported cost to relative tolerance 10⁻¹⁰ or absolute tolerance 10⁻¹⁵.

The other CPU solvers are built from source on a node of the same model with GCC and `-march=native`. network_simplex keeps the flags of its upstream Makefile. The measured interval of an external program covers process startup, reading the images and writing the plan. Every returned plan is checked against the original images: the tables give the largest marginal error and the cost reconstructed from the arcs. R transport can redistribute rounding residuals across pixels when converting the input to integer weights, so its shielding plans carry small marginal errors. Its runs use R seed 1 at both thread counts.

deblais solves the 2,250 pairs at both thread counts. The other CPU solvers solve the 450 pairs at 32 × 32, and images 1001 and 1002 of each class at the four larger sides. A solver skips a side when it did not return on a smaller side of the same pair and thread count, or after two timeouts at that side and thread count on other classes.

## Paired CPU timings

The table uses pairs with validated plans on both core counts to calculate the two medians and the median per-pair speedup. The plot shows each validated timing, including pairs with only one timing available. Blue circles mark one-core solves and orange squares mark sixteen-core solves. The lines connect the median at each resolution for each core count.

| Resolution | Target pairs | Valid 1T | Valid 16T | Matched pairs | Median 1T (s) | Median 16T (s) | Median 1T/16T |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 × 32 | 450 | 450 | 450 | 450 | 0.014 | 0.014 | 0.999 |
| 64 × 64 | 450 | 450 | 450 | 450 | 0.0867 | 0.0565 | 1.48 |
| 128 × 128 | 450 | 450 | 450 | 450 | 0.443 | 0.168 | 2.5 |
| 256 × 256 | 450 | 450 | 450 | 450 | 2.53 | 0.675 | 3.54 |
| 512 × 512 | 450 | 450 | 450 | 450 | 15.6 | 3.31 | 4.53 |

![Wall times of deblais on one and sixteen CPU cores](perf/dotmark-deblais-light.png#only-light)
![Wall times of deblais on one and sixteen CPU cores](perf/dotmark-deblais-dark.png#only-dark)

Per-class cells give paired medians in seconds for one / sixteen cores, followed by the number of matched pairs out of 45. Each class panel shows a box plot when several timings are available and a point for a single timing.

| Class | 32² | 64² | 128² | 256² | 512² |
| --- | --- | --- | --- | --- | --- |
| CauchyDensity | 0.0155 / 0.0156 (45) | 0.0976 / 0.0653 (45) | 0.473 / 0.178 (45) | 2.84 / 0.821 (45) | 17.7 / 3.74 (45) |
| ClassicImages | 0.0134 / 0.0135 (45) | 0.0864 / 0.058 (45) | 0.435 / 0.163 (45) | 2.51 / 0.66 (45) | 14.5 / 3.01 (45) |
| GRFmoderate | 0.0144 / 0.0143 (45) | 0.0888 / 0.0583 (45) | 0.447 / 0.17 (45) | 2.55 / 0.661 (45) | 14.9 / 3.13 (45) |
| GRFrough | 0.0114 / 0.0114 (45) | 0.0765 / 0.051 (45) | 0.407 / 0.161 (45) | 2.28 / 0.606 (45) | 13.1 / 2.93 (45) |
| GRFsmooth | 0.0158 / 0.0157 (45) | 0.0966 / 0.0605 (45) | 0.476 / 0.183 (45) | 2.78 / 0.758 (45) | 16.4 / 3.51 (45) |
| LogGRF | 0.0172 / 0.0171 (45) | 0.0991 / 0.0641 (45) | 0.523 / 0.219 (45) | 2.9 / 0.859 (45) | 18.5 / 4.04 (45) |
| LogitGRF | 0.0156 / 0.0157 (45) | 0.0952 / 0.0635 (45) | 0.501 / 0.195 (45) | 3.09 / 0.947 (45) | 18.6 / 4.2 (45) |
| MicroscopyImages | 0.0121 / 0.0122 (45) | 0.0353 / 0.0336 (45) | 0.265 / 0.129 (45) | 1.54 / 0.453 (45) | 8.9 / 1.89 (45) |
| Shapes | 0.00745 / 0.00766 (45) | 0.0488 / 0.0402 (45) | 0.252 / 0.119 (45) | 1.57 / 0.501 (45) | 9.09 / 2.23 (45) |
| WhiteNoise | 0.00943 / 0.00951 (45) | 0.0583 / 0.0396 (45) | 0.3 / 0.138 (45) | 1.84 / 0.565 (45) | 17.2 / 8.84 (45) |

![Time distributions by image class and resolution](perf/dotmark-classes-light.png#only-light)
![Time distributions by image class and resolution](perf/dotmark-classes-dark.png#only-dark)

## Exact and approximate CPU solvers

GridOT, network_simplex and MatryoshkaIIO return optimal plans. BSP-OT builds an approximate sparse coupling from binary space partitions, and the shielding method of R transport solves on reduced supports. All run on the same nodes, cores and limits as deblais.

Relative cost error is the absolute difference from the reference divided by the reference cost. The reference is the validated deblais 1.2.2 cost of the pair, from the one-core run when both are available. Two validated deblais costs that disagree would leave the errors of the pair undefined.

At 32 × 32, every solver runs the 450 pairs. The ratio is the median over pairs of the solver's time divided by the deblais time at the same thread count.

| Solver | Type | Threads | Returned | Median time (s) | Median ratio to deblais | Median relative error | Largest relative error | Largest marginal L1 error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deblais 1.2.2 | exact | 1 | 450 / 450 | 0.014 | 1 | 0 | 0 | 6.3e-17 |
| deblais 1.2.2 | exact | 16 | 450 / 450 | 0.014 | 1 | 0 | 0 | 6.3e-17 |
| GridOT | exact | 1 | 450 / 450 | 0.00895 | 0.672 | 3.4e-16 | 1.4e-15 | 6.9e-17 |
| GridOT | exact | 16 | 450 / 450 | 0.00882 | 0.657 | 3.4e-16 | 1.4e-15 | 6.9e-17 |
| network_simplex | exact | 1 | 450 / 450 | 0.0957 | 7.05 | 2.7e-16 | 1.6e-15 | 1.3e-16 |
| network_simplex | exact | 16 | 450 / 450 | 0.194 | 14.3 | 2.7e-16 | 1.6e-15 | 1.3e-16 |
| MatryoshkaIIO | exact | 1 | 450 / 450 | 0.0538 | 3.83 | 2.8e-14 | 8.1e-14 | 1.1e-13 |
| MatryoshkaIIO | exact | 16 | 450 / 450 | 0.0542 | 3.84 | 2.8e-14 | 8.1e-14 | 1.1e-13 |
| BSP-OT | approximate | 1 | 450 / 450 | 0.00365 | 0.275 | 4.6e-01 | 2.8e+00 | 3.6e-14 |
| BSP-OT | approximate | 16 | 450 / 450 | 0.00668 | 0.502 | 4.1e-01 | 4.6e+00 | 3.0e-14 |
| R transport shielding | approximate | 1 | 450 / 450 | 0.294 | 21.2 | 5.4e-08 | 2.4e-06 | 1.4e-06 |
| R transport shielding | approximate | 16 | 450 / 450 | 0.306 | 22.2 | 5.4e-08 | 2.4e-06 | 1.4e-06 |

From 64 × 64 on, every solver runs images 1001 and 1002 of the ten classes. Each cell gives the median wall time in seconds over the ten classes, followed by the number of classes with a returned plan. A class without a result counts as slower than any returned one, so a median is shown only when at least six classes returned.

| Solver | Threads | 64² | 128² | 256² | 512² |
| --- | --- | --- | --- | --- | --- |
| deblais 1.2.2 | 1 | 0.0883 (10/10) | 0.464 (10/10) | 2.63 (10/10) | 16.8 (10/10) |
| deblais 1.2.2 | 16 | 0.0603 (10/10) | 0.178 (10/10) | 0.684 (10/10) | 3.4 (10/10) |
| GridOT | 1 | 0.0548 (10/10) | 0.665 (10/10) | 12.1 (10/10) | 206 (9/10) |
| GridOT | 16 | 0.0545 (10/10) | 0.661 (10/10) | 12.1 (10/10) | 206 (9/10) |
| network_simplex | 1 | 3.11 (10/10) | 129 (10/10) | - (0/10) | - (0/10) |
| network_simplex | 16 | 2.61 (10/10) | 63.5 (10/10) | - (0/10) | - (0/10) |
| MatryoshkaIIO | 1 | 0.354 (10/10) | 3.47 (10/10) | 34.5 (10/10) | - (0/10) |
| MatryoshkaIIO | 16 | 0.352 (10/10) | 3.46 (10/10) | 34.6 (10/10) | - (0/10) |
| BSP-OT | 1 | 0.00498 (10/10) | 0.0114 (10/10) | 0.0355 (10/10) | 0.133 (10/10) |
| BSP-OT | 16 | 0.0115 (10/10) | 0.0192 (10/10) | 0.0444 (10/10) | 0.144 (10/10) |
| R transport shielding | 1 | 2.08 (10/10) | 75.7 (10/10) | - (0/10) | - (0/10) |
| R transport shielding | 16 | 2.11 (10/10) | 76.9 (10/10) | - (0/10) | - (0/10) |

| Solver | Largest relative error at 64² | 128² | 256² | 512² |
| --- | --- | --- | --- | --- |
| GridOT | 1.4e-15 | 2.7e-15 | 4.1e-15 | 1.6e-14 |
| network_simplex | 1.6e-15 | 3.7e-15 | - | - |
| MatryoshkaIIO | 6.8e-14 | 7.9e-14 | 5.9e-14 | - |
| BSP-OT | 2.6e+00 | 2.2e+00 | 2.0e+00 | 4.2e+00 |
| R transport shielding | 9.0e-06 | 3.3e-05 | - | - |

The curves follow the same medians. Dashed lines use one core and solid lines sixteen.

![CPU wall time of the exact and approximate solvers on images 1001 and 1002](perf/dotmark-solvers-light.png#only-light)
![CPU wall time of the exact and approximate solvers on images 1001 and 1002](perf/dotmark-solvers-dark.png#only-dark)

The tradeoff chart places each solver at its median relative error and median time. The left panel uses the 450 pairs at 32 × 32, the right one images 1001 and 1002 at 256 × 256. Errors below 10⁻¹⁵ are drawn at the left boundary.

![Wall time and relative cost error of the CPU solvers](perf/dotmark-tradeoff-light.png#only-light)
![Wall time and relative cost error of the CPU solvers](perf/dotmark-tradeoff-dark.png#only-dark)

## GPU solvers

HALO and HOT were measured in an earlier campaign on an NVIDIA GeForce RTX 5090. They were scheduled on 98 pairs each, but returned only the cases below. Their wall times include plan recovery and are not comparable with the CPU nodes above. Errors use the same deblais references.

| GPU solver | Class | Side | Wall time (s) | Relative error |
| --- | --- | --- | --- | --- |
| HALO | CauchyDensity | 32 | 0.932 | 3.0e-06 |
| HALO | ClassicImages | 32 | 0.773 | 1.6e-04 |
| HALO | GRFmoderate | 32 | 0.708 | 3.8e-06 |
| HALO | WhiteNoise | 32 | 0.733 | 9.8e-06 |
| HALO | WhiteNoise | 64 | 1.17 | 4.2e-05 |
| HALO | WhiteNoise | 128 | 1.87 | 2.0e-03 |
| HALO | WhiteNoise | 256 | 6.11 | 1.8e-03 |
| HALO | WhiteNoise | 512 | 28 | 3.2e-03 |
| HOT | CauchyDensity | 32 | 6.24 | 2.7e-04 |
| HOT | ClassicImages | 32 | 1.87 | 2.9e-03 |
| HOT | WhiteNoise | 32 | 1.46 | 4.9e-03 |
| HOT | WhiteNoise | 64 | 1.6 | 5.1e-01 |
| HOT | WhiteNoise | 128 | 2.52 | 3.9e+00 |

HOT reports its internal objective in squared-pixel units. Dividing by n² converts it to the benchmark grid units. The relative error above uses the cost measured from the returned coupling. Up to side 128, HOT uses its dense recovery. At 256 and 512, sparse ordered gluing reconstructs the plan from its two reduced flow arrays.

## Data

- [CPU runs, objectives, status and resource use](data/dotmark-cpu-1.2.2.csv)
- [GPU runs, both HOT objectives and recovery times](data/dotmark-gpu-1.2.2.csv)
- [Coverage by solver and outcome](data/dotmark-coverage-1.2.2.csv)
- [Completion by resolution and thread count](data/dotmark-completion-1.2.2.csv)
- [Solver medians by thread count and side](data/dotmark-solvers-1.2.2.csv)
- [All runs on images 1001 and 1002, including missing results](data/dotmark-pair-1001-1002-1.2.2.csv)
- [Class medians over all available runs at each thread count](data/dotmark-class-medians-1.2.2.csv)

The campaign scripts are in [`reports/benchmarks-1.2.1/dotmark-cpu`](https://github.com/keckj/deblais/tree/main/reports/benchmarks-1.2.1/dotmark-cpu): `job.sh` holds a node, `campaign.py` draws the cases from a queue shared by all jobs and `one.py` times one solve. Run `python reports/benchmarks-1.2.1/refresh_dotmark.py RESULTS MACHINES` at the repository root to rebuild the tables, figures and data files from the per-case JSON files and machine descriptions of the campaign. Run `python reports/benchmarks-1.2.1/figures.py --series dotmark` to redraw the figures from the CSV files with pandas and Matplotlib. Each row gives the class, image numbers, grid size, hardware, thread count and outcome of a case. `cost` is the coupling cost. For HOT, `reported_pixel_cost` is the original optimizer output and `reported_cost` is its conversion to grid units. The reference source, marginal errors and failure detail remain attached to each row.
