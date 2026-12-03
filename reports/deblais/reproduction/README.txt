Reproducing the deblais paper
=============================

All deblais measurements cited by article.tex and performance-121.tex use
release v1.2.1, commit b0820fa84d9f7ad77c17b9ac593027879cb7520a.
The supplement contains only the data and drivers used by the paper.
Other experiment files retained in the repository are not inputs to it.

Measurements
------------
snapshot-121.json records collection time, sources, revision, wheel
checksum, row counts and the outcome of the largest cluster jobs.
sha256-121.txt lists checksums of the journals and control results.

- dotmark_121_cpu.jsonl: 3,790 fresh-process CPU calls on Workstation, i7-9700K,
  one or eight physical cores. All 450 pairs per resolution are present at
  both allocations through side 256. Side 512 has 95 pairs at both
  allocations; this subset is reported on its own table row.
- dotmark_121_gpu.csv: 13 completed GPU observations from the manifest
  at docs/data/dotmark-gpu-1.2.1.csv. The paper uses the
  WhiteNoise 1001--1002 subset. Cost discrepancies are recomputed against
  the matching CPU result, with no inherited reference value.
- clouds_121/measurements.jsonl: 344 records, comprising 299 independent
  cloud solves in dimensions 1--4, 31 shared-site deblais solves, six
  optimal reference returns and eight unsuccessful reference returns.
  The paper's dimensional study uses 224 independent solves in 2D--4D.
  Two solves at 100 million sites have no record: they were stopped after
  more than 22.8 hours (4D integer inputs) and 17.8 hours (shared sites,
  one thread).
  snapshot-121.json records how these durations are obtained.
  Node host names are replaced by node-cNN, one name per physical node.
  The 1D data are preserved but not pooled with the geometric solver.

Regenerate tables and figures
-----------------------------
Install numpy and matplotlib in a Python environment, then from the
repository root:

python3 reports/deblais/reproduction/performance_121.py

This validates release provenance, unique cases, statuses, marginal and
cost checks, and complete seed sets. It writes performance-121.tex,
dotmark-121.pdf and clouds-121.pdf. The old figure entry points delegate to
this same script. Tables are calculated from the data; a few interpretation
paragraphs quote values and must be reviewed when the data change.

From reports/deblais, build the paper twice:

pdflatex -interaction=nonstopmode -halt-on-error article.tex
pdflatex -interaction=nonstopmode -halt-on-error article.tex

Rerun the CPU grid campaign
--------------------------
workstation_dotmark.py verifies version 1.2.1, the DOTmark archive checksum,
affinity, solver status, cost reconstruction and marginals. Install the
published wheel, obtain DOTmark_1.0.zip, and run in a fresh directory with
that archive, eight available physical cores, NumPy and deblais 1.2.1:

python3 /path/to/workstation_dotmark.py

It runs one and eight cores sequentially, atomically writes per-case JSON
files in results/, and safely resumes completed cases. Loading, imports and
validation are outside the solve timer. See the script for the exact
thread affinity and tolerances. DOTmark source:
https://www.stochastik.math.uni-goettingen.de/DOTmark_1.0.zip

GPU reproduction
----------------
The GPU integration helpers are in gpu/gpu_campaign.py, gpu/grid_bench.py
and gpu/grid_recover.py. They require the external HALO/HOT checkouts and
a configured paths JSON; they do not bundle a GPU environment. Use the
--method halo or --method hot branch and the desired image IDs. In this
paper, the completed GPU rows are comparison observations; they are
not a claim of equal accuracy across solvers. Their raw costs and marginal
residuals are recomputed by the harness after return.

HALO source revision: 1671ae690597deea1f17e3928d5ac282f8760d23.
The build integration patch is halo-build.patch. The original host used
CUDA 12.9 with RTX 5090 support. The helpers document the imports and
arguments; exact reproduction also requires those external dependencies.

Rerun a point-cloud case
-----------------------
The supplement bundles the pinned release headers under include/ at its
root. Alternatively, extract them from a repository checkout:

git archive v1.2.1 include | tar -x -C /path/to/release-121

g++ -std=c++17 -O3 -march=native -fopenmp -I/path/to/release-121/include \
    clouds_121/bench.cpp -o /tmp/deblais-121-bench
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=192 OMP_DYNAMIC=FALSE \
    /tmp/deblais-121-bench --dim=4 --n=1000000 --masses=random --threads=192 --seed=1

Use an allocated node for large cases. clouds_121/run.py records the full
job scheduling, generator options and compilation commands;
revision and submission.json identify the run. The bench/same identifiers
hash the revision, compiler version and driver source; reference.id hashes
the reference executable. The reference/ directory preserves its sources.
The solver timer excludes generation and the logs do not retain large plans
for an independent all-pairs certificate.

Certificate controls
--------------------
Compile each of grid_certificate.cpp, certificate_scale.cpp,
marginal_repair.cpp and weighted_cell.cpp against the same pinned headers.
For example:

g++ -std=c++17 -O2 -I/path/to/release-121/include certificate_scale.cpp -o /tmp/certificate-scale-121
/tmp/certificate-scale-121

The *_121.csv files record the results used in the paper. These are small
supplied-plan and local-cell controls, not large-instance performance runs.
