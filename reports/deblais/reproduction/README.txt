Reproducing the ModelNet10 single-pair experiment

The current 1.0.0 runs are documented under "Release 1.0.0 on ModelNet10"
below. The historical CPU and GPU experiments use the same two input files.

Use HALO commit 1671ae690597deea1f17e3928d5ac282f8760d23.
Source: https://github.com/WenzhouXia/HALO
The original asset archives under HALO/examples/assets have SHA-256 digests
chair_0001_points_65536.npz  6b2c2e9c1712a3ed28919bb1de678ed5705f0ab36f74e13d6714a47e8b31fd97
toilet_0001_points_65536.npz d15b069db18163c98d27caadf3910f667027322c7e4cc36448d995e5c825a233

For the CPU results in ../modelnet_cpu.csv, use the deblais 0.3.0 build and
the script in the parent directory. Run on a single available physical core.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 3 python3 ../modelnet_cpu.py /path/to/HALO/examples/assets
The source tree for the historical 0.3.0 experiment had local changes on base 177095b.
Compiler flags for the timed CPU binary were not archived.

For the GPU results in ../modelnet_halo.jsonl, copy bench.py into a scratch
directory containing the HALO checkout under the name HALO. The harness
appends its records to results.jsonl there. Make HALO and its dependencies
importable. The archived run used Python 3.10, NumPy 1.26.4, SciPy 1.15.3
and cuPDLPx compiled for sm_120 using CUDA 12.9. The archived integration
patch for that build is included. Set OPENBLAS_NUM_THREADS=1,
OMP_NUM_THREADS=8 and NUMBA_NUM_THREADS=8. With this environment run

python3 bench.py gpu 512 4096 --reps 3
python3 bench.py gpu 16384 65536
python3 bench.py gpu 4096 --full-check

Only the gpu branch of bench.py supplied results for the paper. The CPU data
came from the separate single-core script above. GPU drivers, system load
and thermals were not recorded in the timing files.
To rebuild the cloud illustration, run
python3 draw_clouds.py /path/to/HALO/examples/assets ../modelnet.pdf
To rebuild the paper, run pdflatex article.tex twice in its directory.

The repeated HALO medians at 16,384 and 65,536 use modelnet_halo_repeat.jsonl
and the same GPU setup. Run "python3 bench.py gpu 65536 16384 --reps 3".
Driver 595.71.05 was observed for this session. The original one-call records
remain in modelnet_halo.jsonl. Each harness checks the final coupling at each
size independently after the timed calls.

compare_starts.py writes the current 15-column schema to standard output.
The original i7 file ../modelnet_starts.csv archives an earlier 12-column run.
Use one pinned core and write the new measurements to a separate file:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 3 python3 compare_starts.py /path/to/HALO/examples/assets > starts-repeat.csv

compare_remblais.py contains the separate host-to-host scalar and dense-plan
timing harness. The GPU session used remblais 2.2.0 at 2f13781, kernox 1.2.0,
symox 0.1.2, PyTorch 2.11.0+cu128, NumPy 2.2.6, and system CUDA 12.9 NVRTC.
Use OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, one pinned CPU core and, when
multiple NVRTC installations coexist, set KERNOX_NVRTC_LIBRARY to the 12.9
libnvrtc.so. Start each invocation below with "taskset -c 3". The argument
ASSETS stands for the path to HALO/examples/assets.

python3 compare_remblais.py ASSETS loss 4096 65536 > loss.csv
python3 compare_remblais.py ASSETS fine 4096 > fine.csv
python3 compare_remblais.py ASSETS fine 65536 --reference-file loss.csv > fine-large.csv
python3 compare_remblais.py ASSETS plan 4096 > plan.csv

../modelnet_remblais.csv concatenates these four outputs and labels each
invocation in the run column. The raw cost in plan mode excludes the entropy
penalty. The 100 and 400 steps are geometric cooling schedules ending at the chosen regularization. The CPU computation of the pairwise distance median precedes the timer. For the example of
two-sided recombination, weighted_example() in
../../balayages-bidirectionnels/experience.py checks both the restricted and
full LP optima.

For the separate CPU timing of the external all-pairs check, add
--audit-file audit.csv to the modelnet_cpu.py invocation above. The per-call
solve times are in ../modelnet_cpu_repeat.csv and the single final-plan check
per size in ../modelnet_cpu_audit.csv. These timings are separate from the
primary i7 sessions used in the table of elapsed times.

The two-setting HALO control in ../modelnet_halo_control.jsonl uses the same
environment and harness as the default GPU run. In a fresh scratch directory:
python3 bench.py gpu 4096 16384 --full-check --reps 3
python3 bench.py gpu 65536 --full-check --reps 3
The largest call exited during initialization in _find_violations_gpu_full
with a CuPy OutOfMemoryError requesting 50,668,406,272 bytes. Its failure
record transcribes the exception. No plan, residual or solve time was obtained.
The stop field in successful HALO records was not populated by the solver.

A separate nine-call initialization audit, modelnet_starts_audit.csv in the
parent directory, uses the same extension SHA-256 as modelnet_starts.csv.
The current compare_starts.py also writes the dual objective, absolute gap
and relative marginal error. The current initialization table uses
modelnet_starts_v1.csv on raymapr. The i7 observations are archival.

DOTmark (deblais 1.0.0)
----------------------
Run "python3 dotmark.py" from this directory with NumPy and Matplotlib.
It reads the raw JSONL journals in ../../dotmark, joins configurations
by class, both image IDs and resolution, prints the paired summaries and
regenerates ../dotmark.pdf. The active comparator subset is specified in
../../dotmark/subset.json. Earlier pilot measurements in the same journals
are outside this subset. No i7 solver timing contributes to the DOTmark
CPU comparison. The CPU reference costs on the RTX host are used only for
accuracy checks.

The DOTmark archive SHA-256 is recorded in ../../dotmark/README.txt.
Release v1.0.0 resolves to 684a879352f51e897025869508c7d91baa9cf987.
On the Core Ultra host the installed CPython 3.12 extension had SHA-256
4e8a83fafd69ddb91a44aa6c5ae82c4512bf3169375b21dbc1cf4570c1c68b31.
The archived CPython 3.10 wheel on the GPU workstation had SHA-256
ec60a4eff94fbabc6eaebe4be1a44290b60d339feeb46a69429c38c87255f7b0.

R shielding used transport 0.15-4 (source commit 86b5d4d, R/fundament.R
and R/lilhelpers.R). The package rounds counts and may sample pixels to
restore the target total of 10^9. The historical harness identifies the
original images and records the returned plan metrics. It did not archive
a seed or the adjusted arrays. Reported marginal errors use the original images.

For HOT at commit 4b0de44, dotmark.py divides the logged reduced objective
in squared pixel units by n^2 to express it on the grid of spacing 1/n. It
prints this value beside the reduced KKT residual and the recovered plan
cost. The logged objective uses x_bar; the recovery consumes x.

For the HOT recovery control, use the pinned HOT checkout on PYTHONPATH,
the PyTorch CUDA environment and the NumPy/Numba versions documented in
../../dotmark/README.txt. Run "python3 check_hot_recovery.py DOTMARK.zip".
Sparse and upstream dense couplings agreed entrywise on 64 x 64 images for
WhiteNoise (239946 positive entries), Shapes (169514), and ClassicImages
(232701), using image IDs 1001 and 1002 in each class.

Matched solver figures for the software reference
------------------------------------------------
Run "python3 solver_comparisons.py" alongside dotmark.py. Both use the raw
journals. The additional script regenerates exact-solvers.pdf (one-core
cost of returning an unregularized solution as resolution increases) and
time-precision.pdf (elapsed time and achieved discrepancies), and prints
the underlying observations. The WhiteNoise case uses IDs 1001 and 1002.
The Core Ultra uses one thread per method and includes the 16-thread deblais
configuration in the operating-point figure. The fixed CPU allocation
differs from the website's best-of-two presentation. The paper also shows
HOT at 512 with host recovery; the website limits HOT to native recovery.
The dashed steps apply the error budget on one axis and require the second
error to be at most 1e-6. The same solver on a separate CPU run supplies
the reference; the reference cost and both marginal and dual checks are
in the GPU journal. Failed attempts stay in the CPU journal.

Release 1.0.0 on ModelNet10
---------------------------
On raymapr (Core Ultra 9 185H), the same installed 1.0.0 extension used
for DOTmark produced modelnet_cpu_v1.csv, modelnet_cpu_v1_audit.csv and
modelnet_starts_v1.csv. We pinned logical CPU 1 and set OMP_NUM_THREADS
and OPENBLAS_NUM_THREADS to 1. With the same two HALO assets and SciPy
1.15.3, run these commands from the reports/deblais directory:

taskset -c 1 python3 modelnet_cpu.py /path/to/HALO/examples/assets --audit-file modelnet_cpu_v1_audit.csv > modelnet_cpu_v1.csv
taskset -c 1 python3 reproduction/compare_starts.py /path/to/HALO/examples/assets > modelnet_starts_v1.csv

The timing harness checks the last result at each size. The initialization
harness checks every recorded call. Both checks run outside the solver timer. The separate audit CSV records exhaustive
check times. The unsuffixed i7 files document the earlier 0.3.0 runs.

Nonuniform integer marginals after 1.0.0
----------------------------------------
Section 7 uses docs/data/integer-perturbation.csv from revision fd56118.
The Cluster prototype ran integer and perturbed solves on identical data for
each (dimension, points_per_cloud, seed). Group by dimension and size, take
the median of seconds separately for each setting, then divide the integer
median by the perturbed median. Job 1806852 used 192 pinned threads on an
EPYC 9654 node. For commands reproducing the flow-policy contrast on the
current implementation, see docs/performance.md at that revision.

Auction and simplex in parallel (release 1.1.0)
-----------------------------------------------
The C++ and Python interfaces are pinned to Git 9722b9df939ce3e2b70f02e19b4292ba37a2e365.
For the nine-geometry table read reports/auction-race/results/paired.csv.
Select the scale suite, AMD EPYC 9655, cores=32, n=100000. Within each
(family, dim) report the median of auction_s, simplex_s and race_s from
the three seeds and count winner=auction. The RSS ratios compare each
race with the faster of that seed's solo solves before taking the median.
The three columns time whole solves. The original four jobs used the
ordinary gate on whole-level auctions. For the separate finest-level
experiment, select job 1812530 in results/guard-paired.csv, phase=large,
baseline=race, variant=race_final, cores=32 in both columns, n=1000000.
The reported Gaussian-to-uniform speedup is the median of the three
within-seed ratios. See reports/auction-race/harness/README.md for the
geometry generators, affinity settings, build provenance and runner.

Translated-grid certificate example (tags v1.1.0 and v1.1.1)
-----------------------------------------------------------
Use one copy of reproduction/grid_certificate.cpp from this supplement. For
each version compile against its headers and run the resulting executable.
From the repository root, with the supplement extracted, for example:

scratch=$(mktemp -d)
for tag in v1.1.0 v1.1.1; do
  mkdir "$scratch/$tag"
  git archive "$tag" include | tar -xf - -C "$scratch/$tag"
  c++ -std=c++17 -O2 -I"$scratch/$tag/include" reports/deblais/reproduction/grid_certificate.cpp -o "$scratch/$tag/check"
  "$scratch/$tag/check" > "$scratch/$tag/result.csv"
  echo "$tag exit status $?"
done

Exit status 1 on v1.1.0 records the historical discrepancy. Status 0 on
v1.1.1 means the relative grid violations and acceptance decisions match
the exhaustive expectation on both plans at each of the four origins.
grid_certificate.csv contains the 16 observations from GCC 11.4.0 with the flags above. The plans are supplied
directly to the verifier. These checks do not time the transport solver.

Weighted local cell control
---------------------------
Use the same weighted_cell.cpp from this supplement against the headers of
each revision. From the repository root with the supplement extracted:

scratch=$(mktemp -d)
for rev in v1.1.1 84b17285bfadbb609387a6bace49fa5423055620 19d4db83b54ece71a1847f0530934587ddeef02d; do
  mkdir "$scratch/$rev"
  git archive "$rev" include | tar -xf - -C "$scratch/$rev"
  c++ -std=c++17 -O0 -I"$scratch/$rev/include" reports/deblais/reproduction/weighted_cell.cpp -o "$scratch/$rev/check"
  "$scratch/$rev/check" > "$scratch/$rev/control.csv"
  echo "$rev exit status $?"
done

weighted_cell.csv adds the full source revision to each output row. We used
GCC 11.4.0 without OpenMP. Each geometry has 64 collinear points in 2D and
the two clouds coincide. For each mass vector the first call starts ddSweep
with one cell, the feasible identity and zero potentials. The CSV gives the
number of auction attempts and aborts, total masses, and maximum absolute
errors over individual row sums and column sums of the returned sweep.
The alternating input has masses 1 and 2, starting with 1. Its exit check
fails on v1.1.1: each arc of the result carries 1. The uniform control has
mass 2 at every site and passes on all three builds. Exit 0 requires both
controls to pass, including the expected auction route for each cell.
Each public solve<2> starts afresh on the original clouds with decomposition,
real flows, min_size=16, auction enabled and one thread. The program checks
each diagonal mass, absence of off-diagonal mass, total mass, zero cost and
optimal status. These controls record correctness and branch selection.


Certificate tolerance and arc-cost rounding (tag v1.1.1)
------------------------------------------------------
From the repository root with this supplement extracted:
scratch=$(mktemp -d)
git archive v1.1.1 include | tar -xf - -C "$scratch"
c++ -std=c++17 -O2 -I"$scratch/include" reports/deblais/reproduction/certificate_scale.cpp -o "$scratch/check"
"$scratch/check" > "$scratch/observed.csv"
diff -u reports/deblais/reproduction/certificate_scale.csv "$scratch/observed.csv"

The supplied identity and swap share the same vertical cost. The exact
excess is the sum of squared horizontal displacements. The program compares
the measured fields and acceptance decisions for all four supplied plans.
The archived build used GCC 11.4.0, IEEE binary64 and round-to-nearest.

Release 1.2.1 (b0820fa84d9f7ad77c17b9ac593027879cb7520a)
--------------------------------------------------------
Compile the four geometric controls against the same tagged headers.
From the repository root with this supplement extracted, using GCC 11.4.0:

scratch=$(mktemp -d)
git archive v1.2.1 include | tar -xf - -C "$scratch"
for ctl in certificate_scale marginal_repair grid_certificate weighted_cell; do
  c++ -std=c++17 -O1 -I"$scratch/include" "reports/deblais/reproduction/$ctl.cpp" -o "$scratch/$ctl" || exit 1
  "$scratch/$ctl" > "$scratch/$ctl.csv" || exit 1
  diff -u "reports/deblais/reproduction/${ctl}_121.csv" "$scratch/$ctl.csv" || exit 1
done

For the December 1 Workstation snapshot run python3 dotmark_121.py from this
directory. The two campaign CSVs under docs/data come from commit
e503856704200a0ce1360804af6f16e33ac31858. The campaign ID includes the
release source commit and wheel SHA-256. The script joins the ten CPU
observations to the original normalized WhiteNoise reference by image IDs
and resolution. Its interval width is (C - old_lower + Cmax * e1) / C,
with Cmax = 2(1-1/n)^2, using ordinary FP64. The Workstation R setup specifies
seed 1. The preceding notes about unseeded R runs concern the older campaign.

Cluster point clouds, 2 December 2026 snapshot (release 1.2.1)
------------------------------------------------------------
From this directory, run python3 cluster_121/figure.py with Matplotlib.
It rebuilds ../cluster-121.pdf and prints the six matched timing and cost
comparisons. measurements.jsonl contains the 267 multidimensional records
available at extraction from OAR jobs 1838619 through 1838622. It includes
222 independent-cloud calls, 31 shared-site deblais calls and 14 reference
calls. The eight status-zero reference attempts are retained in the journal.

bench.cpp generates independent unit-cube clouds and times the solver
internally. The curve includes a size only when every specified seed was
present. Seeds start at 1, with three through 300,000 sites, two at one
and three million, and one at ten million or more. same.cpp uses the same
sites and seed-zero generator as the reference driver and times solve().
reference/ contains the sources from the comparison driver's build directory.
The campaign used its prebuilt executable, identified by SHA-256 in
reference.id. The reference timer encloses run() after graph setup.
The objectives allow a scalar comparison. The dataset contains no plans.

run.py records the campaign arguments, acceptance rule and OpenMP binding.
It is the original OAR worker and expects the release checkout and reference
executable in its cluster directory layout. revision and submission.json
identify the source commit and jobs. All tagged deblais headers matched the
cluster copy byte for byte. The deblais build used GCC 14.2.0, C++17,
-O3 -march=native -fopenmp. Each row records its host and thread allocation.

For a local shared-site replay, extract the supplement at the root of a
deblais checkout containing tag v1.2.1. From that root run the following
with a C++17 compiler and OpenMP. These flags rebuild the reference from
source. Its original binary hash is known but its build flags are unrecorded.

scratch=$(mktemp -d)
git archive v1.2.1 include | tar xf - -C "$scratch"
src=reports/deblais/reproduction/cluster_121
c++ -std=c++17 -O3 -march=native -fopenmp -I"$scratch/include" "$src/same.cpp" -o "$scratch/same"
c++ -std=c++17 -O3 -march=native -fopenmp "$src/reference/bench.cpp" -o "$scratch/reference"
OMP_NUM_THREADS=1 "$scratch/same" 1000 0 same raw random
OMP_NUM_THREADS=1 "$scratch/reference" 1000 --seed=0 --variants=r --no-validate

The printed comparison uses the two scalar objectives and each solver's
termination status. The reference source checks residual artificial flows
against zero. The archived status-zero returns were at 2k, 10k, 50k and
100k sites with both allocations. For the portable table of published
results see docs/data/point-clouds-1.2.1.csv at commit 68a0dd9 (in the
supplement). Filtering its 342 rows to dimension >= 2 yields all 267 journal
records. figure.py checks the join, times, costs, statuses and run IDs before
plotting. Vertical bars span the observed minimum and maximum across seeds.
The compiler field records the worker's installed GCC, including on reference
rows. The 1k smoke test reproduced both archived objectives to all printed
digits locally (deblais 9.12986772762487, reference 9.12986772762481).

To reproduce the two source totals in Section 17 without allocating the
point clouds, start std::mt19937_64 with seed 1 for each dimension d=2,3.
Using the benchmark's libstdc++ distributions, skip the first 2*d*100000000
uniform_real_distribution<double>(0,1) draws for the two coordinate arrays,
then sum the next 100000000 uniform_int_distribution<int>(1,10) draws
into a 64-bit integer.
