# DOTmark

DOTmark contains ten classes of ten grayscale images. All 45 unordered pairs in each class are available at 32, 64, 128, 256 and 512 pixels per side, giving 450 problems per resolution and 2,250 overall. [Schrieber, Schuhmacher and Gottschlich](https://arxiv.org/abs/1610.03368)

deblais 1.2.1 runs on one and eight physical cores of the Intel Core i7-9700K in Workstation. Both CPU runs returned validated optimal plans on 5 of 2,250 scheduled image pairs. At 512 × 512, the WhiteNoise pair 1001 and 1002 took 23.4 s on one core and 15.1 s on eight.

## Protocol

The December 2 rerun measures deblais on Workstation, one solve at a time. The comparison timings come from the earlier Workstation campaign. The CPU runs are pinned to one or eight distinct cores. HALO and HOT use the NVIDIA GeForce RTX 5090. The official integer counts are normalized to unit mass and the transport cost is squared Euclidean distance on a grid with spacing 1/n.

The 1.2.1 wheel runs `deblais.solve_grid(a, b, spacing=1/n, threads=t)` in automatic mode, including empty pixels. CPU wall times cover the solve call. For external CPU programs the measured interval includes process startup and writing the plan. Each result records its marginal errors and the cost reconstructed from its arcs. For deblais, this cost must also agree with the reported cost to relative tolerance 10⁻¹⁰ or absolute tolerance 10⁻¹⁵. R transport can redistribute rounding residuals across pixels when converting the input to integer weights. Its shielding runs use R seed 1 at both thread counts. Marginal errors use the original images. deblais timings require optimal solver status, zero negative mass and maximum marginal error at most 5 × 10⁻¹⁴.

## Paired CPU timings

The table uses pairs with validated plans on both core counts to calculate the two medians and the median per-pair speedup. The plot shows each validated timing, including pairs with only one timing available. Blue circles mark one-core solves and orange squares mark eight-core solves. The lines connect the median at each resolution for each core count.

| Resolution | Target pairs | Valid 1T | Valid 8T | Matched pairs | Median 1T (s) | Median 8T (s) | Median 1T/8T |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32 × 32 | 450 | 1 | 1 | 1 | 0.0129 | 0.0298 | 0.433 |
| 64 × 64 | 450 | 1 | 1 | 1 | 0.0797 | 0.0756 | 1.05 |
| 128 × 128 | 450 | 1 | 1 | 1 | 0.454 | 0.253 | 1.8 |
| 256 × 256 | 450 | 1 | 1 | 1 | 2.69 | 1.14 | 2.36 |
| 512 × 512 | 450 | 1 | 1 | 1 | 23.4 | 15.1 | 1.55 |

![Wall times of deblais on one and eight CPU cores](perf/dotmark-deblais-light.png#only-light)
![Wall times of deblais on one and eight CPU cores](perf/dotmark-deblais-dark.png#only-dark)

Per-class cells give paired medians in seconds for one / eight cores, followed by the number of matched pairs out of 45. Each class panel shows a box plot when several timings are available and a point for a single timing.

| Class | 32² | 64² | 128² | 256² | 512² |
| --- | --- | --- | --- | --- | --- |
| CauchyDensity | — (0) | — (0) | — (0) | — (0) | — (0) |
| ClassicImages | — (0) | — (0) | — (0) | — (0) | — (0) |
| GRFmoderate | — (0) | — (0) | — (0) | — (0) | — (0) |
| GRFrough | — (0) | — (0) | — (0) | — (0) | — (0) |
| GRFsmooth | — (0) | — (0) | — (0) | — (0) | — (0) |
| LogGRF | — (0) | — (0) | — (0) | — (0) | — (0) |
| LogitGRF | — (0) | — (0) | — (0) | — (0) | — (0) |
| MicroscopyImages | — (0) | — (0) | — (0) | — (0) | — (0) |
| Shapes | — (0) | — (0) | — (0) | — (0) | — (0) |
| WhiteNoise | 0.0129 / 0.0298 (1) | 0.0797 / 0.0756 (1) | 0.454 / 0.253 (1) | 2.69 / 1.14 (1) | 23.4 / 15.1 (1) |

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
| deblais 1.2.1 | CPU | 4,500 | 10 | 4,490 | — | 512 |
| network_simplex | CPU | 418 | 0 | 418 | — | — |
| HALO | GPU | 98 | 8 | 90 | — | 512 |
| HOT | GPU | 98 | 5 | 93 | — | 128 |

The solver curves follow WhiteNoise images 1001 and 1002. CPU curves retain their thread count. The GPU curves include plan recovery. Gaps indicate missing or unusable observations.

![CPU and GPU wall time for WhiteNoise images 1001 and 1002](perf/dotmark-solvers-light.png#only-light)
![CPU and GPU wall time for WhiteNoise images 1001 and 1002](perf/dotmark-solvers-dark.png#only-dark)

Relative cost error is the absolute difference from the reference divided by its absolute cost. Each pair uses a validated deblais 1.2.1 result from Workstation, preferring one core. Until a validated local run is available, the archived deblais 1.0.0 optimum is used if available. A disagreement between the two local references leaves the relative errors undefined. The reference sources for completed comparison runs are deblais 1.2.1 Workstation 1 thread (11 comparison runs), archived deblais 1.0.0 (5 comparison runs).

HOT reports its internal objective in squared-pixel units. Dividing by n² converts it to the benchmark grid units. The second cost is measured from the returned coupling. The tradeoff chart places HOT’s reported objective at its optimization time and the recovered plan at its end-to-end time. Up to side 128, HOT uses its dense recovery. At 256 and 512, sparse ordered gluing reconstructs the plan from its two reduced flow arrays. The chart displays errors below 10⁻¹⁵ at its left boundary.

![Wall time and relative cost error, including both HOT objectives](perf/dotmark-tradeoff-light.png#only-light)
![Wall time and relative cost error, including both HOT objectives](perf/dotmark-tradeoff-dark.png#only-dark)

The following rows use images 1001 and 1002. Times are seconds. HOT’s two errors are for the reported and reconstructed objectives, in that order.

| Class | Side | deblais 1T | deblais 8T | GridOT 1T / 8T | HALO total | HOT total | HOT relative errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WhiteNoise | 256 | 2.69 | 1.14 | pending / pending | 6.11 | pending | — |
| WhiteNoise | 512 | 23.4 | 15.1 | pending / pending | 28 | pending | — |
| Shapes | 256 | pending | pending | pending / pending | pending | pending | — |
| Shapes | 512 | pending | pending | pending / pending | pending | pending | — |
| ClassicImages | 256 | pending | pending | pending / pending | pending | pending | — |
| ClassicImages | 512 | pending | pending | pending / pending | pending | pending | — |

## Data

- [CPU runs, objectives, status and resource use](data/dotmark-cpu-1.2.1.csv)
- [GPU runs, both HOT objectives and recovery times](data/dotmark-gpu-1.2.1.csv)
- [Coverage by solver and outcome](data/dotmark-coverage-1.2.1.csv)
- [Completion by resolution and thread count](data/dotmark-completion-1.2.1.csv)
- [WhiteNoise comparison rows, including missing results](data/dotmark-whitenoise-1.2.1.csv)
- [Class medians over all available runs at each thread count](data/dotmark-class-medians-1.2.1.csv)

Run `python reports/benchmarks-1.2.1/refresh_dotmark.py RESULTS` at the repository root to rebuild the tables, figures and coverage counts from the Workstation per-run JSON directory. Run `python reports/benchmarks-1.2.1/figures.py --series dotmark` from the repository root to redraw the figures from the CSVs with pandas and Matplotlib. The raw files identify the class, image numbers, grid size, hardware, thread count and outcome of each case. `cost` is the coupling cost. For HOT, `reported_pixel_cost` is the original optimizer output and `reported_cost` is its conversion to grid units. The reference source, marginal errors and failure detail remain attached to each row.
