# DOTmark

DOTmark contains ten classes of ten grayscale images. All 45 unordered pairs in each class are available at 32, 64, 128, 256 and 512 pixels per side, giving 450 problems per resolution and 2,250 overall. [Schrieber, Schuhmacher and Gottschlich](https://arxiv.org/abs/1610.03368)

deblais 1.2.1 runs on one and eight physical cores of the Intel Core i7-9700K in Workstation. The December 2 Workstation run has recorded 3,790 of 4,500 runs. Both core counts returned validated optimal plans on 1,895 of 2,250 pairs. At 512 × 512 the median across 95 matched pairs is 23 s on one core and 8.48 s on eight.

## Protocol

The December 2 rerun measures deblais on Workstation, one solve at a time. The comparison timings come from the earlier Workstation campaign. The CPU runs are pinned to one or eight distinct cores. HALO and HOT use the NVIDIA GeForce RTX 5090. The official integer counts are normalized to unit mass and the transport cost is squared Euclidean distance on a grid with spacing 1/n.

The 1.2.1 wheel runs `deblais.solve_grid(a, b, spacing=1/n, threads=t)` in automatic mode, including empty pixels. CPU wall times cover the solve call. For external CPU programs the measured interval includes process startup and writing the plan. Each result records its marginal errors and the cost reconstructed from its arcs. For deblais, this cost must also agree with the reported cost to relative tolerance 10⁻¹⁰ or absolute tolerance 10⁻¹⁵. R transport can redistribute rounding residuals across pixels when converting the input to integer weights. Its shielding runs use R seed 1 at both thread counts. Marginal errors use the original images. deblais timings require optimal solver status, zero negative mass and maximum marginal error at most 5 × 10⁻¹⁴.

## Paired CPU timings

The table uses pairs with validated plans on both core counts to calculate the two medians and the median per-pair speedup. The plot shows each validated timing, including pairs with only one timing available. Blue circles mark one-core solves and orange squares mark eight-core solves. The lines connect the median at each resolution for each core count.

| Resolution | Target pairs | Valid 1T | Valid 8T | Matched pairs | Median 1T (s) | Median 8T (s) | Median 1T/8T |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 × 32 | 450 | 450 | 450 | 450 | 0.0191 | 0.0196 | 0.978 |
| 64 × 64 | 450 | 450 | 450 | 450 | 0.118 | 0.08 | 1.42 |
| 128 × 128 | 450 | 450 | 450 | 450 | 0.613 | 0.269 | 2.18 |
| 256 × 256 | 450 | 450 | 450 | 450 | 3.52 | 1.27 | 2.69 |
| 512 × 512 | 450 | 95 | 95 | 95 | 23 | 8.48 | 2.94 |

![Wall times of deblais on one and eight CPU cores](perf/dotmark-deblais-light.png#only-light)
![Wall times of deblais on one and eight CPU cores](perf/dotmark-deblais-dark.png#only-dark)

Per-class cells give paired medians in seconds for one / eight cores, followed by the number of matched pairs out of 45. Each class panel shows a box plot when several timings are available and a point for a single timing.

| Class | 32² | 64² | 128² | 256² | 512² |
| --- | --- | --- | --- | --- | --- |
| CauchyDensity | 0.0214 / 0.0222 (45) | 0.134 / 0.0946 (45) | 0.654 / 0.272 (45) | 3.99 / 1.48 (45) | 31.5 / 11.6 (10) |
| ClassicImages | 0.0185 / 0.0186 (45) | 0.118 / 0.0809 (45) | 0.596 / 0.27 (45) | 3.47 / 1.22 (45) | 22.5 / 7.4 (10) |
| GRFmoderate | 0.0194 / 0.0198 (45) | 0.122 / 0.0823 (45) | 0.631 / 0.276 (45) | 3.52 / 1.27 (45) | 21.8 / 7.61 (10) |
| GRFrough | 0.0157 / 0.0163 (45) | 0.103 / 0.0728 (45) | 0.568 / 0.269 (45) | 3.14 / 1.17 (45) | 18.9 / 7.15 (10) |
| GRFsmooth | 0.0214 / 0.0221 (45) | 0.131 / 0.0874 (45) | 0.664 / 0.287 (45) | 3.87 / 1.41 (45) | 24.4 / 8.32 (10) |
| LogGRF | 0.0236 / 0.0241 (45) | 0.136 / 0.0917 (45) | 0.724 / 0.337 (45) | 4.11 / 1.49 (45) | 30.3 / 10.2 (9) |
| LogitGRF | 0.0214 / 0.0221 (45) | 0.132 / 0.0894 (45) | 0.69 / 0.304 (45) | 4.33 / 1.63 (45) | 27.7 / 8.77 (9) |
| MicroscopyImages | 0.0163 / 0.017 (45) | 0.048 / 0.0476 (45) | 0.355 / 0.201 (45) | 2.15 / 0.787 (45) | 13.5 / 4.56 (9) |
| Shapes | 0.00988 / 0.0102 (45) | 0.0657 / 0.0561 (45) | 0.343 / 0.172 (45) | 2.14 / 0.831 (45) | 18.3 / 5.57 (9) |
| WhiteNoise | 0.013 / 0.0133 (45) | 0.0802 / 0.0556 (45) | 0.42 / 0.221 (45) | 2.52 / 1.09 (45) | 22.3 / 13.2 (9) |

![Time distributions by image class and resolution](perf/dotmark-classes-light.png#only-light)
![Time distributions by image class and resolution](perf/dotmark-classes-dark.png#only-dark)

## Solver comparison

Each method has its own scheduled subset. The CPU comparison uses the image pairs in the published comparison manifest and repeats each on one and eight cores. HALO and HOT target the same 98 pairs each, including images 1001 and 1002 of WhiteNoise, Shapes and ClassicImages at both 256 and 512 pixels per side. Counts below are runs, so one CPU pair can contribute two timings. Pending entries have no completed journal record.

| Solver | Device | Scheduled | Usable | Pending | Other recorded outcomes | Largest usable side |
| --- | --- | --- | --- | --- | --- | --- |
| BSP-OT | CPU | 422 | 2 | 420 | — | 32 |
| GridOT | CPU | 422 | 1 | 421 | — | 32 |
| MatryoshkaIIO | CPU | 422 | 0 | 422 | — | — |
| R transport shielding | CPU | 422 | 0 | 422 | — | — |
| deblais 1.2.1 | CPU | 4,500 | 3,790 | 710 | — | 512 |
| network_simplex | CPU | 418 | 0 | 418 | — | — |
| HALO | GPU | 98 | 8 | 90 | — | 512 |
| HOT | GPU | 98 | 5 | 93 | — | 128 |

The solver curves follow WhiteNoise images 1001 and 1002. CPU curves retain their thread count. The GPU curves include plan recovery. Gaps indicate missing or unusable observations.

![CPU and GPU wall time for WhiteNoise images 1001 and 1002](perf/dotmark-solvers-light.png#only-light)
![CPU and GPU wall time for WhiteNoise images 1001 and 1002](perf/dotmark-solvers-dark.png#only-dark)

Relative cost error is the absolute difference from the reference divided by its absolute cost. Each pair uses a validated deblais 1.2.1 result from Workstation, preferring one core. Until a validated local run is available, the archived deblais 1.0.0 optimum is used if available. A disagreement between the two local references leaves the relative errors undefined. The reference sources for completed comparison runs are deblais 1.2.1 Workstation 1 thread (16 comparison runs).

HOT reports its internal objective in squared-pixel units. Dividing by n² converts it to the benchmark grid units. The second cost is measured from the returned coupling. The tradeoff chart places HOT’s reported objective at its optimization time and the recovered plan at its end-to-end time. Up to side 128, HOT uses its dense recovery. At 256 and 512, sparse ordered gluing reconstructs the plan from its two reduced flow arrays. The chart displays errors below 10⁻¹⁵ at its left boundary.

![Wall time and relative cost error, including both HOT objectives](perf/dotmark-tradeoff-light.png#only-light)
![Wall time and relative cost error, including both HOT objectives](perf/dotmark-tradeoff-dark.png#only-dark)

The following rows use images 1001 and 1002. Times are seconds. HOT’s two errors are for the reported and reconstructed objectives, in that order.

| Class | Side | deblais 1T | deblais 8T | GridOT 1T / 8T | HALO total | HOT total | HOT relative errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WhiteNoise | 256 | 2.55 | 1.1 | pending / pending | 6.11 | pending | — |
| WhiteNoise | 512 | 22.3 | 14 | pending / pending | 28 | pending | — |
| Shapes | 256 | 2.51 | 0.823 | pending / pending | pending | pending | — |
| Shapes | 512 | 18.6 | 4.8 | pending / pending | pending | pending | — |
| ClassicImages | 256 | 3.99 | 1.55 | pending / pending | pending | pending | — |
| ClassicImages | 512 | 24.4 | 8.9 | pending / pending | pending | pending | — |

## Data

- [CPU runs, objectives, status and resource use](data/dotmark-cpu-1.2.1.csv)
- [GPU runs, both HOT objectives and recovery times](data/dotmark-gpu-1.2.1.csv)
- [Coverage by solver and outcome](data/dotmark-coverage-1.2.1.csv)
- [Completion by resolution and thread count](data/dotmark-completion-1.2.1.csv)
- [WhiteNoise comparison rows, including missing results](data/dotmark-whitenoise-1.2.1.csv)
- [Class medians over all available runs at each thread count](data/dotmark-class-medians-1.2.1.csv)

Run `python reports/benchmarks-1.2.1/refresh_dotmark.py RESULTS` at the repository root to rebuild the tables, figures and coverage counts from the Workstation per-run JSON directory. Run `python reports/benchmarks-1.2.1/figures.py --series dotmark` from the repository root to redraw the figures from the CSVs with pandas and Matplotlib. The raw files identify the class, image numbers, grid size, hardware, thread count and outcome of each case. `cost` is the coupling cost. For HOT, `reported_pixel_cost` is the original optimizer output and `reported_cost` is its conversion to grid units. The reference source, marginal errors and failure detail remain attached to each row.
