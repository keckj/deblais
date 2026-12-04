# Slow MicroscopyImages pairs of deblais 1.2.1

Two DOTmark solves of the 1.2.1 CPU campaign took far longer than the rest:
MicroscopyImages 512 x 512, pairs 1002-1008 (timeout at 3600 s on 1 and 16
threads) and 1005-1006 (3322 s on 1 thread, 2771 s on 16). Every other pair
at 512 x 512 takes at most 47 s, and deblais 1.0.0 solved both pairs in 3 to 14 s.

## Scripts

All run from the campaign directory on the cluster, with the inputs of the campaign.

- `solve.py N GROUP FIRST SECOND THREADS`: one `deblais.solve_grid` call,
  as in `../one.py`, with the solver statistics on stderr.
- `job.sh`, `part.sh`: the two pairs and the control pair 1001-1002 at 1 and
  16 threads, with a source build of v1.2.1 compiled with
  `-DDEBLAIS_LEVEL_STATS -DDEBLAIS_DD_STATS`, and py-spy stack samples.
- `instr.sh`: the same with the prints of `instr.patch` on the marginal
  restoration path of `solve.hpp`, applied to `git archive v1.2.1`, and
  compiled with `-DDEBLAIS_ARCH=x86-64-v3` like the PyPI wheels.
- `sweep.sh`: all 2,250 pairs at one thread with the build of `instr.sh`,
  two minutes per solve, recording which ones enter the recovery.

## Findings

1. The multiscale start and the final simplex behave normally on both pairs:
   about 10 s on one thread and 2 to 3 s on sixteen.
2. After the final simplex, `restoreGeometricFlows` checks every site's
   marginal at a relative tolerance of `1e-9` (`rawMarginalsAgree`). The
   floating-point tree flows carry an absolute rounding of a few units in the
   last place of the total mass (here 8.8e-16 and 9.0e-16). On the site of
   smallest mass of the image (8.4e-7 and 7.8e-7) this is just above `1e-9`
   relative, so the check fails:

   ```
   1002-1008: [agree] source site 132221: mass 8.3774566650390625e-07 diff 8.77202e-16 (1 arc)
   1005-1006: [agree] target site 13:     mass 7.778930664062507e-07  diff 9.02233e-16 (3 arcs)
   ```

   The aggregate test that follows would accept the plan by four orders of
   magnitude (`(error + roundoff) * price_bound` = 2e-15 against
   `1e-9 * mean_cost` = 2e-13 and 2e-11), but it only applies when every
   site passed.
3. The exact reconstruction of the forest flows (`normalizedForestFlows`)
   then finds an arc with a negative shipment: the basis is infeasible by the
   same rounding. `restoreGeometricFlows` returns false.
4. `recoverGeometricMasses` (commit b32436a, new in 1.2) then restarts the
   simplex on the full 215,530 x 167,866 problem, seeded only by a
   one-dimensional projection, without the multiscale start or the
   decomposition. This takes about an hour. The plan returned for 1005-1006
   after 3322 s has the same cost and the same marginal error (9.0e-16) as the
   rejected one.

Whether a solve takes this path depends on the rounding of the tree flows,
hence on the build and on the thread count: the source build without `-march`
passed both pairs on 1, 2, 4, 8 and 16 threads, but entered the recovery once
on 16 threads for 1002-1008. With `-march=x86-64-v3` (FMA), like the wheel,
1002-1008 enters it on 1, 2, 4, 8 and 16 threads, and 1005-1006 on one thread.

The sweep of all 2,250 pairs at one thread with that build finds exactly these
two pairs: 2,248 solves pass the per-site check, the two others enter the
recovery.

## Fix in 1.2.2

`rawMarginalsAgree` now accepts a site whose difference is at most 64 ulp
of the total mass, provided this stays below `1e-6` of the site's mass. An
atom smaller than the rounding of the total, as in the test
`translatedSmallAtoms`, still goes through the recovery. With this change
the two pairs pass the check and take 19 s and 13 s on one thread (local
build with `-march=x86-64-v3`). The cost of 1005-1006 differs from the
recovered plan of 1.2.1 by `1e-14` relative.

A warm restart of the recovery from the rejected forest was tried first and
dropped: it took 253 s (14 million pivots) on 1005-1006 and ended on a forest
that was infeasible by the same rounding.

The deblais cases of the campaign were rerun with a 1.2.2 wheel built like
the 1.2.1 one (cibuildwheel, manylinux_2_28, `-DDEBLAIS_ARCH=x86-64-v3`).
The 1.2.1 results are kept in `archive-1.2.1/` of the campaign directory.

## Sixteen-thread times at small sides

The 1.2.2 run is faster than the 1.2.1 run on sixteen threads at small sides
(median 0.014 s against 0.043 s at side 32, 0.057 s against 0.083 s at 64),
and identical on one thread and from side 256 on. The two runs used
different nodes of the same model (node-c46 and node-c47 for 1.2.1, mostly node-c51
for 1.2.2). `ab.sh` alternates the two wheels (`venv121/` and `venv/`) on one
node with the pinning of the campaign, on three classes at sides 32, 64 and
128, three times. On node-c50 (job 1925459) both wheels give the same
medians: 0.0093 and 0.0094 s at side 32 on sixteen threads, 0.0385 and
0.0391 s at 64, 0.125 s at 128. The difference comes from the nodes, not
from the release.

## Logs

Cluster job outputs are in `diag/out/JOB` on the cluster: 1908390 and
1908391 (source build, 1 and 16 threads), 1908697 (prints, no `-march`),
1908886 (prints, x86-64-v3), 1909283 (sweep).
