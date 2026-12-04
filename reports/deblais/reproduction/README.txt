Reproducing the deblais paper
=============================

The deblais measurements cited by article.tex and performance-121.tex use
release v1.2.1, commit b0820fa84d9f7ad77c17b9ac593027879cb7520a, except the
DOTmark CPU calls. Those use release v1.2.2, which is v1.2.1 plus
release-122.patch: the per-site marginal check before output restoration
accepts a rounding of up to 64 ulp of the total mass (capped at 1e-6 of the
site's mass). The 1.2.1 check sent two MicroscopyImages pairs at side 512
through a recovery of about an hour.
The supplement contains only the data and drivers used by the paper.
Other experiment files retained in the repository are not inputs to it.

Measurements
------------
snapshot-121.json records collection time, sources, revision, wheel
checksum, row counts and the outcome of the largest cluster jobs.
sha256-121.txt lists checksums of the journals and control results.

- dotmark_121_cpu.jsonl: 4,500 fresh-process CPU calls on nodes with two
  AMD EPYC 9655 processors, one physical core or sixteen physical cores of
  one NUMA domain. All 450 pairs per resolution are present at both
  allocations. Host names are not recorded; each row gives the CPU model.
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
The drivers are in reports/benchmarks-1.2.1/dotmark-cpu. job.sh holds one
whole node under OAR, records its description in logs/machine-JOB.txt and
starts campaign.py, which draws cases from a queue shared by all jobs and
atomically writes one JSON file per case in results/. one.py times one
solve in a fresh process and checks status, cost reconstruction and
marginals; loading, imports and validation are outside the solve timer.
Place DOTmark_1.0.zip (SHA-256
11156bef4a1e1710f5f394271ea24d49e95a7b341d9ee0fa0feda50b43bc8201) in data/
and install deblais 1.2.2 and NumPy in venv/. The same campaign also times
the external grid solvers for the documentation; the paper uses only the
deblais rows. To freeze them:

python3 reports/deblais/reproduction/snapshot_dotmark_121.py RESULTS LOGS

DOTmark source:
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
The build integration patch is halo-build.patch. The GPU host was a
workstation with an RTX 5090, an eight-core Intel i7-9700K and CUDA 12.9. The helpers document the imports and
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
