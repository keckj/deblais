Reproducing the deblais paper
=============================

The paper describes release 1.2.3 of deblais, commit
a7afa606a61caa0bba17c0b50a5d0f0111283b9f (tag v1.2.3). The supplement holds
its headers in include/ and its license files at the root: deblais is
distributed under the MIT or the Apache-2.0 license (LICENSE-MIT,
LICENSE-APACHE, THIRD_PARTY.md). The DOTmark CPU calls use the 1.2.3 wheel
published on PyPI; the comparisons with Bonneel's network simplex
(reproduction/bonneel) and with the lazy solver of POT (reproduction/pot),
the memory pass (reproduction/memory), the large point clouds
(reproduction/clouds) and the certificate controls use these headers.

The history of the repository was rewritten on 5 December 2026 to rename
machines in its documentation and report files. No library source file
changed at any commit; the commit identifiers quoted here and in the
measurement records are those of the rewritten history.

The scripts, drivers, controls and measurement files of this supplement were
written for the paper and are distributed under the same terms as deblais.
halo-build.patch also carries context lines of the HALO sources, which keep
the license of their authors, and two reference headers adapted from LEMON
and their derivatives keep the LEMON license (clouds/reference/NOTICE.txt
and LICENSE-LEMON.txt).

The supplement contains only the data and drivers used by the paper.

The ancillary files of the arXiv preprint are this supplement without
article.tex, figures.tex, performance.tex, article.pdf and the five figure
files of reports/deblais, which are the source package and the PDF of the
preprint itself. Copy the sources of the preprint into reports/deblais
before building the paper from the ancillary files.

Measurements
------------
snapshot.json records collection times, sources, revisions, the wheel
checksum, row counts, jobs and nodes. sha256.txt lists checksums of the data
files. Host names of cluster nodes are shortened to node-cNN or node-fNN:
the cluster name is removed and the node index kept, one label per physical
node; each row also gives the CPU model. The label is in the field node of
the DOTmark journals and in the field host of the four measurements.jsonl
files (clouds, bonneel, pot and memory).

- bonneel/measurements.jsonl: the 168 calls of the comparison with
  Bonneel's network simplex: deblais 1.2.3 and the reference on 42 planar
  instances with exactly balanced masses (seven sizes from 1,000 to 100,000
  sites per cloud, both measures on shared sites or two distinct clouds,
  three seeds), each solved on one thread and on sixteen, each call alone on
  a whole node with two AMD EPYC 9655 processors. Each row gives the job,
  the node, the CPU model, the compiler and its flags, the number of CPUs
  the job allowed (192), the node memory, the revision, the identifier of
  the binary, the output line of the program, the hash of the instance
  arrays that the program printed, the cost, the status and the peak
  resident memory of the process in KiB (maxrss_kb). For deblais, seconds is
  the complete solve() call; for the reference, seconds is run() alone and
  setup_seconds the construction of the graph, costs and supplies before
  it. All 168 calls reported optimal status. The Python driver starts each
  program directly, and Linux carries the peak resident memory of a process
  across exec: maxrss_kb is never below what the driver occupied,
  15,464 KiB, which is the value of 30 deblais rows, at up to 5,000
  sites. Every row of the reference is above it. The paper takes the peaks
  of deblais from memory/measurements.jsonl.
- pot/measurements.jsonl: the 126 calls of the comparison with the lazy
  exact solver of POT 0.9.7 on the same 42 instances: deblais 1.2.3 on one
  thread and on sixteen, and ot.solve_sample(..., lazy=True) on one thread,
  each call alone on a whole node with two AMD EPYC 9655 processors. The
  rows of deblais have the fields of bonneel/measurements.jsonl, with the
  same floor under maxrss_kb (17,036 KiB at least, in 30 rows); the rows of
  POT are above it. For POT, seconds is the complete solve_sample call; cost
  is the value that POT reports and plan_cost the cost recomputed from the
  plan it returns; support, negative_flows and marginal_error describe that
  plan; baseline_maxrss_kb is the peak resident memory of the process just
  before the call and maxrss_kb just after it, in KiB; pot, numpy, scipy and
  python are the versions that the process reports, and cpus_bound the CPU
  it was bound to. All 126 calls reported optimal status.
- memory/measurements.jsonl: the 84 calls of the memory pass: deblais 1.2.3
  again on the 42 instances, on one thread and on sixteen, each started by
  the launcher memory/peak.c, in one job on a whole node of the same model.
  The rows have the fields of the deblais rows of
  bonneel/measurements.jsonl. Here maxrss_kb is the peak resident memory
  that the launcher read for the program alone, reported_maxrss_kb the peak
  that the program printed before it ended, and floor_maxrss_kb the peak
  that the launcher read for an empty program: 0 KiB. The kernel of the node
  (field kernel, Linux 6.12) counts the resident pages of a process per
  processor and folds these counts into a total by batches of twice as many
  pages as there are online processors (online_cpus, page_bytes): 384 pages,
  1,536 KiB. The peak is taken from that total: it is approximate, and a
  program that stays below one batch reads as zero. The fields check_* come
  from a second run of the same call with memory/resident.c preloaded:
  check_maxrss_kb is the peak that the launcher read for that run;
  check_mapped_rss_kb is the resident memory when the solve has returned, as
  the page tables of the process hold it (Rss of /proc/self/smaps_rollup);
  check_counted_rss_kb and check_counted_hwm_kb are VmRSS and VmHWM of
  /proc/self/status at the same moment. For VmRSS this kernel sums the
  counts of all processors, and check_counted_rss_kb equals
  check_mapped_rss_kb in every record. In 25 records check_mapped_rss_kb
  exceeds check_maxrss_kb, by up to 2,768 KiB: there the peak of the run is
  too low by at least that much. The paper takes the peaks of deblais on
  these instances from maxrss_kb of this file and states these differences;
  it does not use the times of this pass.
- pot/default_limit.jsonl: the status and the cost that the same solver
  reports with its default limit of 100,000 pivots, on the first instance
  of each family at each size: 14 untimed calls of pot/default_limit.py,
  in a separate job on four cores of a node of the same model. From 10,000
  sites the call ends with the warning that the limit was reached before
  optimality, and the cost it reports is not the optimal one.
- dotmark_cpu.jsonl: the 4,500 deblais 1.2.3 calls of the DOTmark grid
  campaign, each in a fresh process, on nodes with two AMD EPYC 9655
  processors, on one physical core or on sixteen physical cores of one NUMA
  domain: 450 pairs per side, sides 32 to 512, at both allocations. Each row
  gives the CPU model, pinned cores, thread count, node and start time.
  peak_memory_mb is the peak resident memory of the process in MiB (the
  KiB of ru_maxrss divided by 1024), here and in dotmark_solvers.jsonl;
  the paper prints megabytes of 10^6 bytes.
- dotmark_solvers.jsonl: 4,900 scheduled cases of the other CPU programs
  (GridOT, MatryoshkaIIO, Bonneel's network simplex, R shielding, BSP-OT):
  450 pairs at side 32 and pair 1001-1002 of each class at sides 64 to 512,
  at both allocations. They ran in the same jobs as the deblais calls, one
  job per DOTmark class: for each pair and side, each program was scheduled
  on one core and then on sixteen, beginning with deblais, on the same node.
  MatryoshkaIIO uses its default build (MYEPS 1e-9) up to side 256 and a
  second build with MYEPS 1e-12 at side 512, as its instructions prescribe;
  failures of the default build at side 512, from separate jobs on nodes of
  the same model, are kept in snapshot.json. Each call ran under an
  address-space limit of 90% of the node memory and a 3,600 s limit on the
  Python process that launches the program and checks its plan. Every
  outcome is kept: returned plans with their evaluated cost and marginals,
  errors with the exit code and last message, timeouts and skipped cases
  with the reason. snapshot.json records the source revisions and the
  compiler.
- process_start.csv: median, minimum, maximum and 90th percentile of the
  elapsed times, and median CPU time of the child, of 20 timed runs, on one
  and sixteen cores, of an empty process, of each compiled program and of R
  shielding on a 2 x 2 pair, of Rscript loading transport, and of one
  complete R shielding call at side 32; then of 100 interleaved side-32
  calls of BSP-OT and GridOT with their program, images and plan in the
  campaign directory, on the network file system (*_side32_home), or in
  /tmp, in node memory (*_side32_tmp). A control job ran it on 5 December
  2026, after the campaign, on node-c52, a whole node of the same model that
  ran no job of the DOTmark campaign (dotmark-cpu/overhead.py). overhead.py
  reported the campaign directory on an nfs4 file system and /tmp on a tmpfs
  file system; its log is not part of the supplement.
- dotmark_gpu.csv: 13 completed GPU observations of HALO and HOT, from the
  GPU manifest of the repository documentation. The paper uses the
  WhiteNoise 1001-1002 subset. Cost discrepancies are recomputed against the
  matching CPU result of dotmark_cpu.jsonl, with no inherited reference
  value. The campaign_id column is the identifier of that manifest, a
  repository revision followed by a digest; HALO and HOT do not call the
  library, so these observations do not depend on its release.
- clouds/measurements.jsonl: the 346 calls of the point-cloud campaign of
  release 1.2.3, each alone on a whole node with two AMD EPYC 9655
  processors: 300 independent-cloud calls in dimensions 1-4 on 192 threads,
  32 shared-site calls of deblais on one thread and on sixteen, and 14 calls
  of the reference program on the shared-site instances up to 100,000 sites,
  of which six reported optimal status and eight INFEASIBLE (status error).
  The launcher clouds/peak.c starts every program, stops it after 30 hours
  (limit_seconds) and reads its peak resident memory. A call stopped at the
  limit has the status timeout, a null returncode, and neither seconds nor
  cost. One call ended that way, at 100 million sites: the 4D integer-mass
  independent clouds. seconds is the solver's own timer in the
  independent-cloud calls, the clock of the program around the solve in the
  shared-site calls of deblais, and the reference's own timer in its calls;
  wall is the elapsed time of the whole process, which also generates its
  input. maxrss_kb is the peak of the program alone in KiB, and
  floor_maxrss_kb the peak that the launcher reads for an empty program:
  0 KiB, because the kernel of these nodes counts resident pages by batches
  (see memory/measurements.jsonl). revision, library and headers_sha256
  identify the headers: package.py checks that digest against include/ at
  the root of the supplement. The paper's dimensional study uses the 225
  independent-cloud calls in 2D-4D. The 1D data are preserved but not pooled
  with the geometric solver.
- grid_certificate.csv, certificate_scale.csv, marginal_repair.csv and
  weighted_cell.csv: the certificate and local-cell controls (see below).

Regenerate tables and figures
-----------------------------
Install numpy and matplotlib in a Python environment, then run:

python3 reports/deblais/reproduction/performance.py

This validates release provenance, unique cases, statuses, marginal and cost
checks, complete seed sets, the point-cloud schedule of clouds/run.py and
the complete schedules of bonneel/run.py, pot/run.py and memory/run.py with
one instance hash per instance, the same in the three. performance.py,
snapshot_dotmark.py and package.py check with assert statements and refuse
to run under python -O. performance.py writes performance.tex, bonneel.pdf,
dotmark.pdf, cpusolvers.pdf, clouds.pdf and memory.pdf next to article.tex.
Tables and the numbers of the generated text are calculated from the data or
checked against it, except the two integer totals at 100 million sites,
which totals.cpp reproduces; the script also checks the measured numbers
that the abstract and the introduction of article.tex state. From
reports/deblais, build the paper twice:

pdflatex -interaction=nonstopmode -halt-on-error article.tex
pdflatex -interaction=nonstopmode -halt-on-error article.tex

package.py rebuilds this supplement from a git checkout of the library
repository and checks that performance.py, run in the extracted copy, writes
the same performance.tex. It needs the private list of host and project
identifiers against which the archive contents were checked before
publication, and stops without it.

Files not named elsewhere in this text: article.pdf is the paper as built
from these sources, and figures.tex holds its hand-drawn diagrams.
clouds/figure.py runs performance.py. In dotmark-cpu, wrapper.cpp is the
driver that build.sh compiles against BSP-OT, GridOT and network_simplex,
iio_export.py adds a sparse plan export to the benchmark program of
MatryoshkaIIO before its build, and shield.R is the R shielding call.

Rerun the CPU grid campaign
---------------------------
The drivers are in reproduction/dotmark-cpu. job.sh holds one whole node
under OAR (the scheduler project is a placeholder, PROJECT), records its
description in logs/machine-JOB.txt and starts campaign.py, which draws
cases from a queue shared by all jobs and atomically writes one JSON file
per case in results/. The machine description records the SHA-256 of the
wheel, the imported version and a byte-for-byte comparison of each wheel
member under deblais/ with its installed counterpart; the freezer accepts a
machine log only if at least one member was compared, all matched, and the
digest equals the one that PyPI lists for that file (PYPI_SHA256 in
snapshot_dotmark.py). The machine logs name the hosts and are not part of
this supplement. Result records name the execution node, not the job. one.py
times one solve in a fresh process and checks the imported version, status,
cost reconstruction and marginals; loading, imports and validation are
outside the solve timer. job.sh runs in ~/dotmark-cpu-123 on the cluster,
with this layout:

  cpu/          the files of reproduction/dotmark-cpu
  data/         DOTmark_1.0.zip (SHA-256
                11156bef4a1e1710f5f394271ea24d49e95a7b341d9ee0fa0feda50b43bc8201)
  wheel/        the deblais 1.2.3 wheel for CPython 3.13 on manylinux x86-64,
                whose SHA-256 is recorded in snapshot.json; the freezer
                checks that it equals the digest that PyPI lists for that
                file
  venv/         a Python 3.13 environment with that wheel and NumPy installed
  src/          checkouts of BSP-OT, GridOT, MatryoshkaIIO and
                network_simplex at the revisions of snapshot.json
  tools/        eigen-3.4.0, a LEMON build (hg a278d16bd2d0) in lemon/,
                and r-env/, an R environment with transport 0.15-4
  logs/         created before submission: OAR writes job output there

build.sh compiles the other programs on a node of the campaign model and
writes bin/revisions.txt. One job per class was submitted from the working
directory:

oarsub -S "./cpu/job.sh --groups CLASS"

A job stops before its walltime and can be resubmitted: claimed cases that
did not finish are released after LIMIT + 900 s. To freeze the results:

python3 reports/deblais/reproduction/snapshot_dotmark.py RESULTS MACHINES REVISIONS

RESULTS is the results/ directory of the campaign, MACHINES the directory of
the machine-JOB.txt files and REVISIONS the bin/revisions.txt written by
build.sh. The freezer checks that every scheduled case has exactly one
result and stages the two journals, the DOTmark fields of snapshot.json and
sha256.txt before it replaces any of them; performance.py then checks
statuses and usability. overhead.py measures the fixed costs of a call and
how placing its files on the network file system changes its latency.

DOTmark source:
https://www.stochastik.math.uni-goettingen.de/DOTmark_1.0.zip

The other DOTmark programs are not bundled: BSP-OT, GridOT, MatryoshkaIIO,
network_simplex, LEMON and the R package transport keep the licenses of
their authors, and build.sh fetches nothing on its own. The point-cloud
reference is the exception: its adapted network simplex headers are bundled
in clouds/reference (see below).

GPU reproduction
----------------
The GPU integration helpers are in gpu/gpu_campaign.py, gpu/grid_bench.py
and gpu/grid_recover.py. They require the external HALO/HOT checkouts and a
configured paths JSON; they do not bundle a GPU environment. The paths JSON
gives archive (DOTmark_1.0.zip), output (the directory of
measurements.jsonl), host_lock (a lock file that serializes the runs on the
host), and halo and hot (the checkouts placed on PYTHONPATH). Run
gpu_campaign.py with the paths JSON and no --method: it schedules the
missing cases, restricted to the pairs, groups, sizes and gpu_methods of the
JSON file named by DOTMARK_SUBSET. Without that variable it schedules every
class, pair and size for four methods, two of which need further checkouts.
The paper uses neither of these two, and the reference method of
grid_bench.py expects another release of the library. To repeat the eight
observations that the paper uses, run it once with

  {"groups": ["WhiteNoise"], "pairs": [[1001, 1002]],
   "sizes": [32, 64, 128, 256, 512], "gpu_methods": ["halo"]}

and once with

  {"groups": ["WhiteNoise"], "pairs": [[1001, 1002]],
   "sizes": [32, 64, 128], "gpu_methods": ["hot"]}

The driver writes measurements.jsonl, one record per case keyed by method,
group, n, first and second; its fields are not the columns of
dotmark_gpu.csv, which was extracted from the GPU manifest of the repository
documentation, and no converter is included. For HOT, the reported_cost
column of dotmark_gpu.csv is the driver's reported_pixel_cost divided by
n^2, and its recovery_seconds column is the driver's seconds minus
solve_seconds. The driver runs each case in a worker process with PYTHONPATH
set to the solver's checkout, OPENBLAS_NUM_THREADS=1 and, for HALO and HOT,
OMP_NUM_THREADS=8 and NUMBA_NUM_THREADS=8. A direct worker call with
--method needs the same environment. In this paper, the completed GPU rows
are comparison observations; they are not a claim of equal accuracy across
solvers. Their raw costs and marginal residuals are recomputed by the
harness after return.

HALO source revision: 1671ae690597deea1f17e3928d5ac282f8760d23, run with
solver_engine="cupdlpx" (gpu/grid_bench.py). The HOT revision was not
recorded with these observations. The frozen HOT observations cover sides
32 to 128, and the harness recovered its coupling with the authors' dense
routine (recover_transport_plan); gpu/grid_recover.py, a sparse
northwest-corner recovery, applies only above side 128. The build
integration patch is halo-build.patch. The GPU host was a workstation with
an RTX 5090, an eight-core Intel i7-9700K and CUDA 12.9. The helpers
document the imports and arguments; exact reproduction also requires those
external dependencies.

Rerun the comparison with Bonneel's network simplex
---------------------------------------------------
reproduction/bonneel holds the two programs (deblais.cpp and bonneel.cpp),
the instance generator they share (instance.h), the campaign driver (run.py)
and its job script (job.sh). run.py expects next to it the headers of the
release in include/ and the two reference headers in reference/. From the
root of the supplement:

cd reports/deblais/reproduction/bonneel
cp -r ../../../../include include
mkdir -p reference logs
cp ../clouds/reference/network_simplex_simple.h reference/
cp ../clouds/reference/full_bipartitegraph.h reference/

One case by hand, with the arguments N SEED shared|distinct:

g++ -std=c++17 -O3 -march=native -fopenmp -Iinclude deblais.cpp -o /tmp/case-deblais
g++ -std=c++17 -O3 -march=native -fopenmp -Ireference bonneel.cpp -o /tmp/case-bonneel
export OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=16
/tmp/case-deblais 20000 0 distinct
/tmp/case-bonneel 20000 0 distinct

The campaign used OMP_PROC_BIND=spread on one thread. Each program prints
the hash of its instance arrays, its time, its cost and its peak resident
memory; bonneel.cpp also prints the set-up time before run(). The reference
keeps 17 bytes per pair of sites: 170 GB at 100,000 sites per cloud and
6.8 GB at 20,000. A smaller check is 5000 0 distinct with
OMP_NUM_THREADS=1: the reference peaks at 0.43 GB and both programs print
the instance hash 2ffb630a5498d7bd of the records.

The campaign is python3 run.py in a job that holds a whole node with an AMD
EPYC 9655 processor (job.sh is the OAR script; run.py checks the CPU model
and an affinity of at least 192 CPUs). Submit it once per node with
oarsub -S ./job.sh; the published records come from four such jobs. On any
other machine run.py stops at these checks before it measures anything: use
the commands above for single cases. Several jobs can share the schedule:
each case is claimed with a lock file in results/ and is never repeated.
run.py compiles both programs with the flags above and names each binary
after a SHA-256 of the revision, the compiler version, the flags and the
sources (the program, instance.h and every file of include/ or reference/).
With g++ 14.2.0 and the files above, these names are those of the field
benchmark_id of the records. submission.json identifies the four OAR jobs.
measurements.jsonl holds the files of results/, sorted by size, family,
seed, thread count and program, with the host names shortened and with the
release named by its published commit in the field revision and in the
names of benchmark_id, which hash it. That concatenation was done by hand;
no script of the supplement performs it.

Rerun the comparison with the lazy solver of POT
------------------------------------------------
reproduction/pot holds the program that writes an instance to a file
(instance.cpp, on ../bonneel/instance.h), the Python program that reads it
and times POT (pot.py), the campaign driver (run.py), its job script
(job.sh) and requirements.txt, which pins by hash the three wheels of the
campaign: numpy 2.5.5, POT 0.9.7 and scipy 1.18.1, for CPython 3.13 on
x86-64 Linux. deblais is the program ../bonneel/deblais.cpp. From the root
of the supplement:

cd reports/deblais/reproduction/pot
cp -r ../../../../include include
mkdir -p logs
python3.13 -m venv venv
venv/bin/pip install --require-hashes --only-binary :all: -r requirements.txt

One case by hand, with the arguments N SEED shared|distinct:

g++ -std=c++17 -O3 -march=native -fopenmp -I. instance.cpp -o /tmp/case-instance
venv/bin/python pot.py 5000 0 distinct /tmp/case-instance

pot.py prints a JSON record: the hash of the instance (2ffb630a5498d7bd
for this case), the time of the solve_sample call, the cost that POT
reports, the cost recomputed from its plan, and the peak resident memory
of the process before and after the call. It passes max_iter=10**15: with
the default limit of 100,000 pivots the solver stops before optimality on
these instances from 10,000 sites, which default_limit.py shows. The lazy
solver keeps two bits of state per pair of sites: 2.5 GB at 100,000 sites
per cloud. pot.py is the file that ran, byte for byte, because its hash
enters the field benchmark_id of the records; the comment on its line 57
is cut short and should end with "is too low for these instances".

The campaign is python3 run.py in a job that holds a whole node with an AMD
EPYC 9655 processor (job.sh is the OAR script), under the conditions of
the previous section; run.py also checks that venv holds exactly the
packages of requirements.txt. The published records come from six such
jobs, which submission.json identifies. measurements.jsonl holds the
files of results/, sorted by size, family, seed, program and thread
count, with the host names shortened; that concatenation was done by
hand.

Rerun the memory pass
---------------------
reproduction/memory holds the driver (run.py), its job script (job.sh), the
launcher (peak.c) and the library of the second run (resident.c). The
program is ../bonneel/deblais.cpp. From the root of the supplement:

cd reports/deblais/reproduction/memory
cp -r ../../../../include include
cp ../bonneel/deblais.cpp ../bonneel/instance.h .
mkdir -p logs

One case by hand, with the program compiled in the section on Bonneel's
network simplex; the arguments of the launcher are REPORT LIMIT_SECONDS
PROGRAM and the arguments of the program:

gcc -O2 peak.c -o /tmp/case-peak
OMP_NUM_THREADS=1 /tmp/case-peak /tmp/case-report.json 3600 /tmp/case-deblais 20000 0 distinct
cat /tmp/case-report.json

The report gives maxrss_kb, the peak resident memory of the program in KiB
as wait4 returns it to the launcher, and whether the program was stopped at
the limit. Started from a shell or from a Python driver instead, the same
program prints a peak that is never below what that parent occupied. The
second run of a case preloads resident.c, which writes the resident memory
of the process when the program asks for its own peak, after the solve:

gcc -O2 -shared -fPIC resident.c -o /tmp/case-resident.so -ldl
LD_PRELOAD=/tmp/case-resident.so RESIDENT_REPORT=/tmp/case-resident.json OMP_NUM_THREADS=1 /tmp/case-peak /tmp/case-report.json 3600 /tmp/case-deblais 20000 0 distinct
cat /tmp/case-resident.json

mapped_rss_kb is what the page tables of the process hold; counted_rss_kb
and counted_hwm_kb are VmRSS and VmHWM of /proc/self/status. On Linux 6.2
and later the kernel folds its count of resident pages by batches, and the
peak of the report can be below mapped_rss_kb, by more on a machine with
more processors.

The pass is python3 run.py in one job on a whole node with an AMD EPYC 9655
processor (job.sh), under the conditions of the comparison with Bonneel's
network simplex: it compiles the program with the same flags, so that its
records carry the benchmark_id of that campaign, and lasts a few minutes.
submission.json identifies the job. measurements.jsonl holds the files of
results/, sorted by family, size, thread count and seed, with the host
names shortened; that concatenation was done by hand.

Rerun a point-cloud case
------------------------
From reproduction/clouds, with the headers of the release in include/
(cp -r ../../../../include include):

g++ -std=c++17 -O3 -march=native -fopenmp -Iinclude bench.cpp -o /tmp/clouds-bench
OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=192 OMP_DYNAMIC=FALSE \
    /tmp/clouds-bench --dim=4 --n=1000000 --masses=random --threads=192 --seed=1

same.cpp is compiled the same way. Use an allocated node for large cases.
totals.cpp replays the integer-mass generator of bench.cpp without solving:
with g++ 14.2, the compiler of the campaign, it prints the totals 549957899
(2D) and 550022583 (3D) that the paper quotes at 100 million sites.
run.py is the campaign driver and records the full job scheduling, generator
options and compilation commands; job.sh is its OAR script. Replaying it
requires: an OAR job on a whole node with an AMD EPYC 9655 processor (it
checks the CPU model and an affinity of at least 192 CPUs), a working
directory named by the full revision that holds revision, include/,
bench.cpp, same.cpp, peak.c and run.py, and the reference executable. It
starts every program through the launcher peak.c, which stops a program
after 30 hours and reads its peak resident memory (see the memory pass
above). run.py runs the executable named reference-DIGEST, where DIGEST is
the content of reference.id, and stops if its SHA-256 differs. Only when
reference.id is absent does it copy ~/ns_bench/c47/int/bench to
reference-DIGEST and write its SHA-256 to reference.id. The supplement keeps
reference.id, the SHA-256 of the executable used in the campaign. That
executable was built from clouds/reference (bench.cpp and its headers)
before the campaign; its build command was not recorded, so a rebuilt
executable has another hash. To use one, delete reference.id from the
working directory and place the executable at ~/ns_bench/c47/int/bench
before the first start; its records then carry the new digest.
submission.json identifies the OAR jobs; each ran its calls one after the
other, the six longest first, each on a node of its own. measurements.jsonl
holds the files of results/, sorted by kind, dimension, masses, size, thread
count and seed, with the host names shortened; that concatenation was done
by hand. The bench and same identifiers hash the revision, the digest of the
headers, the compiler version and the source of the program (bench.cpp or
same.cpp). The solver timer excludes generation, and the logs do not retain
large plans for an independent all-pairs certificate.

clouds/reference/NOTICE.txt gives the authors and licenses of the reference
sources: network_simplex_simple.h and full_bipartitegraph.h are by Nicolas
Bonneel, adapted from LEMON, and are covered with their derivatives by the
LEMON license in clouds/reference/LICENSE-LEMON.txt. bench.cpp also includes
transport_simplex.h, colgen_simplex.h, colgen_multiscale.h and gpu_pricer.h,
which implement variants that the paper does not use; they are shipped so
that bench.cpp compiles.

Certificate controls
--------------------
Compile each of grid_certificate.cpp, certificate_scale.cpp,
marginal_repair.cpp and weighted_cell.cpp against the release headers in
include/ at the root of the supplement. For example:

g++ -std=c++17 -O2 -I../../../include certificate_scale.cpp -o /tmp/certificate-scale
/tmp/certificate-scale

The .csv files of the same names record the results used in the paper. These
are small supplied-plan and local-cell controls, not large-instance
performance runs.
