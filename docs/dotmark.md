# DOTmark

DOTmark contains ten classes of ten grayscale images. All 45 unordered pairs in each class are available at 32, 64, 128, 256 and 512 pixels per side, giving 450 problems per resolution and 2,250 overall. [Schrieber, Schuhmacher and Gottschlich](https://arxiv.org/abs/1610.03368)

deblais 1.2.3 runs on one and sixteen physical cores of a dual-socket AMD EPYC 9655 node. The campaign completed all 4,500 solves. Both core counts returned validated optimal plans on 2,250 of 2,250 pairs. At 512 × 512 the median across 450 matched pairs is 15.4 s on one core and 3.3 s on sixteen.

## Protocol

Each job holds a whole dual-socket AMD EPYC 9655 node (2 × 96 cores) and runs one solve at a time. A solve is pinned to one or sixteen physical cores of the same NUMA domain, with `OMP_PLACES=cores` and `OMP_PROC_BIND=spread`. The address space of a solve is limited to 90 % of the node memory, and a solve is stopped after 3,600 s. The official integer counts are normalized to unit mass and the transport cost is squared Euclidean distance on a grid with spacing 1/n.

The 1.2.3 wheel runs `deblais.solve_grid(a, b, spacing=1/n, threads=t)` in automatic mode, including empty pixels, in a fresh Python process. Its wall time covers the solve call. The whole CPU campaign, deblais and the other solvers, ran again with this release. A deblais timing counts only if the solver status is optimal, no mass is negative, the largest marginal error is at most 5 × 10⁻¹⁴ and the cost reconstructed from the arcs agrees with the reported cost to relative tolerance 10⁻¹⁰ or absolute tolerance 10⁻¹⁵.

The other CPU solvers are built from source on a node of the same model with GCC and `-march=native`. network_simplex keeps the flags of its upstream Makefile. The measured interval of an external program covers process startup, reading the images and writing the plan. Every returned plan is checked against the original images: the tables give the largest marginal error and the cost reconstructed from the arcs. R transport can redistribute rounding residuals across pixels when converting the input to integer weights, so its shielding plans carry small marginal errors. Its runs use R seed 1 at both thread counts.

deblais solves the 2,250 pairs at both thread counts. The other CPU solvers solve the 450 pairs at 32 × 32, and images 1001 and 1002 of each class at the four larger sides. A solver skips a side when it did not return on a smaller side of the same pair and thread count, or after two timeouts at that side and thread count on other classes.

## Paired CPU timings

The table uses pairs with validated plans on both core counts to calculate the two medians and the median per-pair speedup. The plot shows each validated timing, including pairs with only one timing available. Blue circles mark one-core solves and orange squares mark sixteen-core solves. The lines connect the median at each resolution for each core count.

| Resolution | Target pairs | Valid 1T | Valid 16T | Matched pairs | Median 1T (s) | Median 16T (s) | Median 1T/16T |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 × 32 | 450 | 450 | 450 | 450 | 0.0137 | 0.0138 | 0.993 |
| 64 × 64 | 450 | 450 | 450 | 450 | 0.0854 | 0.0555 | 1.48 |
| 128 × 128 | 450 | 450 | 450 | 450 | 0.437 | 0.166 | 2.51 |
| 256 × 256 | 450 | 450 | 450 | 450 | 2.5 | 0.673 | 3.57 |
| 512 × 512 | 450 | 450 | 450 | 450 | 15.4 | 3.3 | 4.55 |

![Wall times of deblais on one and sixteen CPU cores](perf/dotmark-deblais-light.png#only-light)
![Wall times of deblais on one and sixteen CPU cores](perf/dotmark-deblais-dark.png#only-dark)

Per-class cells give paired medians in seconds for one / sixteen cores, followed by the number of matched pairs out of 45. Each class panel shows a box plot when several timings are available and a point for a single timing.

| Class | 32² | 64² | 128² | 256² | 512² |
| --- | --- | --- | --- | --- | --- |
| CauchyDensity | 0.0152 / 0.0152 (45) | 0.0957 / 0.0644 (45) | 0.467 / 0.174 (45) | 2.81 / 0.798 (45) | 17.5 / 3.58 (45) |
| ClassicImages | 0.0133 / 0.0133 (45) | 0.085 / 0.0567 (45) | 0.428 / 0.161 (45) | 2.48 / 0.66 (45) | 14.5 / 3.02 (45) |
| GRFmoderate | 0.0141 / 0.0141 (45) | 0.0873 / 0.057 (45) | 0.44 / 0.167 (45) | 2.5 / 0.659 (45) | 14.7 / 3.04 (45) |
| GRFrough | 0.0112 / 0.0114 (45) | 0.0753 / 0.0503 (45) | 0.402 / 0.158 (45) | 2.25 / 0.593 (45) | 13 / 2.89 (45) |
| GRFsmooth | 0.0155 / 0.0155 (45) | 0.0952 / 0.0597 (45) | 0.47 / 0.18 (45) | 2.76 / 0.759 (45) | 16.3 / 3.42 (45) |
| LogGRF | 0.0168 / 0.0169 (45) | 0.0979 / 0.0626 (45) | 0.516 / 0.216 (45) | 2.87 / 0.823 (45) | 18.4 / 4 (45) |
| LogitGRF | 0.0152 / 0.0154 (45) | 0.0937 / 0.0621 (45) | 0.492 / 0.191 (45) | 3.05 / 0.929 (45) | 18.5 / 4.12 (45) |
| MicroscopyImages | 0.0118 / 0.012 (45) | 0.0342 / 0.033 (45) | 0.26 / 0.128 (45) | 1.52 / 0.444 (45) | 8.82 / 1.93 (45) |
| Shapes | 0.00736 / 0.00762 (45) | 0.0481 / 0.0401 (45) | 0.249 / 0.117 (45) | 1.56 / 0.502 (45) | 8.99 / 2.24 (45) |
| WhiteNoise | 0.00925 / 0.00933 (45) | 0.0573 / 0.0391 (45) | 0.295 / 0.134 (45) | 1.81 / 0.562 (45) | 17.1 / 8.91 (45) |

![Time distributions by image class and resolution](perf/dotmark-classes-light.png#only-light)
![Time distributions by image class and resolution](perf/dotmark-classes-dark.png#only-dark)

## Exact and approximate CPU solvers

GridOT, network_simplex and MatryoshkaIIO return optimal plans. BSP-OT builds an approximate sparse coupling from binary space partitions, and the shielding method of R transport solves on reduced supports. All run on the same nodes, cores and limits as deblais.

Relative cost error is the absolute difference from the reference divided by the reference cost. The reference is the validated deblais 1.2.3 cost of the pair, from the one-core run when both are available. Two validated deblais costs that disagree would leave the errors of the pair undefined.

At 32 × 32, every solver runs the 450 pairs. The ratio is the median over pairs of the solver's time divided by the deblais time at the same thread count.

| Solver | Type | Threads | Returned | Median time (s) | Median ratio to deblais | Median relative error | Largest relative error | Largest marginal L1 error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deblais 1.2.3 | exact | 1 | 450 / 450 | 0.0137 | 1 | 0 | 0 | 6.3e-17 |
| deblais 1.2.3 | exact | 16 | 450 / 450 | 0.0138 | 1 | 0 | 0 | 6.3e-17 |
| GridOT | exact | 1 | 450 / 450 | 0.0154 | 1.11 | 3.4e-16 | 1.4e-15 | 6.9e-17 |
| GridOT | exact | 16 | 450 / 450 | 0.0167 | 1.15 | 3.4e-16 | 1.4e-15 | 6.9e-17 |
| network_simplex | exact | 1 | 450 / 450 | 0.101 | 7.59 | 2.7e-16 | 1.6e-15 | 1.3e-16 |
| network_simplex | exact | 16 | 450 / 450 | 0.171 | 12.9 | 2.7e-16 | 1.6e-15 | 1.3e-16 |
| MatryoshkaIIO | exact | 1 | 450 / 450 | 0.0617 | 4.56 | 2.8e-14 | 8.1e-14 | 1.1e-13 |
| MatryoshkaIIO | exact | 16 | 450 / 450 | 0.0619 | 4.52 | 2.8e-14 | 8.1e-14 | 1.1e-13 |
| BSP-OT | approximate | 1 | 450 / 450 | 0.0136 | 0.946 | 4.5e-01 | 4.0e+00 | 2.4e-14 |
| BSP-OT | approximate | 16 | 450 / 450 | 0.0139 | 0.929 | 4.5e-01 | 2.9e+00 | 5.9e-14 |
| R transport shielding | approximate | 1 | 450 / 450 | 0.541 | 40.9 | 5.4e-08 | 2.4e-06 | 1.4e-06 |
| R transport shielding | approximate | 16 | 450 / 450 | 0.524 | 38.8 | 5.4e-08 | 2.4e-06 | 1.4e-06 |

From 64 × 64 on, every solver runs images 1001 and 1002 of the ten classes. Each cell gives the median wall time in seconds over the ten classes, followed by the number of classes with a returned plan. A class without a result counts as slower than any returned one, so a median is shown only when at least six classes returned.

| Solver | Threads | 64² | 128² | 256² | 512² |
| --- | --- | --- | --- | --- | --- |
| deblais 1.2.3 | 1 | 0.0868 (10/10) | 0.456 (10/10) | 2.59 (10/10) | 16.7 (10/10) |
| deblais 1.2.3 | 16 | 0.059 (10/10) | 0.176 (10/10) | 0.696 (10/10) | 3.67 (10/10) |
| GridOT | 1 | 0.0645 (10/10) | 0.675 (10/10) | 12.2 (10/10) | 205 (9/10) |
| GridOT | 16 | 0.0639 (10/10) | 0.665 (10/10) | 12 (10/10) | 205 (9/10) |
| network_simplex | 1 | 3.1 (10/10) | 126 (10/10) | - (0/10) | - (0/10) |
| network_simplex | 16 | 2.63 (10/10) | 63.1 (10/10) | - (1/10) | - (0/10) |
| MatryoshkaIIO | 1 | 0.357 (10/10) | 3.47 (10/10) | 34.4 (10/10) | - (0/10) |
| MatryoshkaIIO | 16 | 0.356 (10/10) | 3.47 (10/10) | 34.5 (10/10) | - (0/10) |
| BSP-OT | 1 | 0.0109 (10/10) | 0.0173 (10/10) | 0.0401 (10/10) | 0.148 (10/10) |
| BSP-OT | 16 | 0.00665 (10/10) | 0.0122 (10/10) | 0.0372 (10/10) | 0.138 (10/10) |
| R transport shielding | 1 | 2.39 (10/10) | 76.2 (10/10) | - (0/10) | - (0/10) |
| R transport shielding | 16 | 2.36 (10/10) | 76.3 (10/10) | - (0/10) | - (0/10) |

| Solver | Largest relative error at 64² | 128² | 256² | 512² |
| --- | --- | --- | --- | --- |
| GridOT | 1.4e-15 | 2.7e-15 | 4.1e-15 | 1.6e-14 |
| network_simplex | 1.6e-15 | 3.7e-15 | 5.9e-16 | - |
| MatryoshkaIIO | 6.8e-14 | 7.9e-14 | 5.9e-14 | - |
| BSP-OT | 2.6e+00 | 2.5e+00 | 2.2e+00 | 2.5e+00 |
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

- [CPU runs, objectives, status and resource use](data/dotmark-cpu-1.2.3.csv)
- [GPU runs, both HOT objectives and recovery times](data/dotmark-gpu-1.2.3.csv)
- [Coverage by solver and outcome](data/dotmark-coverage-1.2.3.csv)
- [Completion by resolution and thread count](data/dotmark-completion-1.2.3.csv)
- [Solver medians by thread count and side](data/dotmark-solvers-1.2.3.csv)
- [All runs on images 1001 and 1002, including missing results](data/dotmark-pair-1001-1002-1.2.3.csv)
- [Class medians over all available runs at each thread count](data/dotmark-class-medians-1.2.3.csv)

The campaign scripts are in [`reports/benchmarks-1.2.1/dotmark-cpu`](https://github.com/keckj/deblais/tree/main/reports/benchmarks-1.2.1/dotmark-cpu): `job.sh` holds a node, `campaign.py` draws the cases from a queue shared by all jobs and `one.py` times one solve. Run `python reports/benchmarks-1.2.1/refresh_dotmark.py RESULTS MACHINES` at the repository root to rebuild the tables, figures and data files from the per-case JSON files and machine descriptions of the campaign. Run `python reports/benchmarks-1.2.1/figures.py --series dotmark` to redraw the figures from the CSV files with pandas and Matplotlib. Each row gives the class, image numbers, grid size, hardware, thread count and outcome of a case. `cost` is the coupling cost. For HOT, `reported_pixel_cost` is the original optimizer output and `reported_cost` is its conversion to grid units. The reference source, marginal errors and failure detail remain attached to each row.
