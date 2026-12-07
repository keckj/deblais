"""Publish the point-cloud campaign of deblais 1.2.3.

Run at the repository root:

    python reports/benchmarks-1.2.1/refresh_clouds.py

The records are those of reports/deblais/reproduction/clouds: the size sweep
on two independent clouds in dimensions 1 to 4, on 192 threads, and the test
case of network_simplex with the same points on both sides, on one and sixteen
threads, with network_simplex itself up to 100,000 points. Each call ran alone
on a dual-socket AMD EPYC 9655 node and was stopped if it had not returned
after 30 hours. The script rebuilds the CSV, the figure, and the tables and
sentences of the README and of the guide that quote these timings. The
published file names the hardware, never the hosts.
"""

import csv
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from figures import exponent, render_clouds
from refresh_comparison import edit, memory, seconds, three, update_table

VERSION = "1.2.3"
REVISION = "a7afa606a61caa0bba17c0b50a5d0f0111283b9f"
RECORDS = Path("reports/deblais/reproduction/clouds/measurements.jsonl")
CSV = Path(f"docs/data/point-clouds-{VERSION}.csv")
N = 100_000_000
SWEEP = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000, N]
SHARED = [k * 10**p for p in range(3, 9) for k in (1, 2, 5) if k * 10**p <= N]
# network_simplex stores every pair: it was run up to this size.
REFERENCE_LIMIT = 100_000
LIMIT = 30 * 3600
MASS_LABELS = {"uniform": "Assignment", "integer": "Integer masses", "random": "Real masses"}
# The statuses that network_simplex prints as numbers, in the order of its ProblemType.
REFERENCE_STATUS = {0: "INFEASIBLE", 1: "OPTIMAL"}
FIELDS = [
    "kind", "n", "dimension", "masses", "threads", "seed", "status", "solver_status",
    "seconds", "cost", "peak_memory_mb", "limit_seconds", "job", "cpu", "compiler",
    "cpus_allowed", "node_memory_bytes", "revision", "benchmark_id",
]
WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
SHARED_HEADER = f"| Points per cloud | deblais {VERSION}, 1 thread | deblais {VERSION}, 16 threads |"
SWEEP_HEADER = "| Points per cloud | Masses | 1D | 2D | 3D | 4D |"
LINE_HEADER = "| Points per cloud | Assignment | Integer masses | Real masses |"
EXPONENT_HEADER = "| Dimension | Assignment exponent | Integer masses exponent | Real masses exponent |"


def seeds(n):
    return 3 if n <= 300_000 else 2 if n <= 3_000_000 else 1


def schedule():
    """The calls of clouds/run.py: kind, size, dimension, masses, seed, threads."""
    calls = [
        ("cloud", n, dim, masses, seed, 192)
        for n in SWEEP
        for seed in range(1, seeds(n) + 1)
        for dim in range(1, 5)
        for masses in MASS_LABELS
    ]
    for n in SHARED:
        for threads in (1, 16):
            calls.append(("same", n, 2, "random", 0, threads))
            if n <= REFERENCE_LIMIT:
                calls.append(("reference", n, 2, "random", 0, threads))
    return calls


def rows():
    records = {}
    for line in RECORDS.read_text().splitlines():
        r = json.loads(line)
        key = (r["kind"], r["n"], r["dimension"], r["masses"], r["seed"], r["threads"])
        if key in records:
            raise ValueError(f"{key} is recorded twice")
        records[key] = r
    calls = schedule()
    if set(calls) != set(records) or len(calls) != len(records):
        raise ValueError(f"{len(records)} records for {len(calls)} scheduled calls")
    out = []
    for key in sorted(calls):
        kind, n = key[:2]
        r = records[key]
        if (
            r["revision"] != REVISION
            or r["library"] != VERSION
            or "EPYC 9655" not in r["cpu"]
            or r["cpus_allowed"] != 192
            or r["limit_seconds"] != LIMIT
            # What the launcher of the campaign adds to the peak of a program.
            or not 0 <= r["floor_maxrss_kb"] <= 4096
        ):
            raise ValueError(f"unexpected record for {key}")
        timed = r["status"] == "ok"
        if kind == "reference":
            # The time, the status and the cost that network_simplex printed for this call.
            found = re.findall(
                r"^  time=([0-9.eE+-]+)s.*?\(not validated\) status=(\d+) cost=([0-9.eE+-]+)", r["output"], re.M | re.S
            )
            if len(found) != 1 or r["returncode"] != 0 or r["status"] not in ("ok", "error"):
                raise ValueError(f"unexpected output of network_simplex for {key}")
            value, cost = float(found[0][0]), float(found[0][2])
            solver_status = REFERENCE_STATUS[int(found[0][1])]
            if timed != (solver_status == "OPTIMAL") or (timed and (value, cost) != (r["seconds"], r["cost"])):
                raise ValueError(f"status of network_simplex for {key}")
        elif timed:
            if (
                r["returncode"] != 0
                or not r["output"].rstrip().endswith(" optimal")
                or not math.isfinite(r["seconds"])
                or r["seconds"] <= 0
                or not math.isfinite(r["cost"])
            ):
                raise ValueError(f"invalid timing or solver status for {key}")
            solver_status, value, cost = "optimal", r["seconds"], r["cost"]
        elif r["status"] == "timeout" and r["returncode"] is None and r["wall"] >= LIMIT and n == N:
            solver_status, value, cost = "", "", ""
        else:
            raise ValueError(f"unexpected status {r['status']} for {key}")
        out.append(
            {
                "kind": kind,
                "n": n,
                "dimension": r["dimension"],
                "masses": r["masses"],
                "threads": r["threads"],
                "seed": r["seed"],
                "status": r["status"],
                "solver_status": solver_status,
                "seconds": value,
                "cost": cost,
                # Peak resident memory of the process, in units of 10^6 bytes.
                "peak_memory_mb": r["maxrss_kb"] * 1024 / 1e6,
                "limit_seconds": r["limit_seconds"],
                "job": r["job"],
                "cpu": r["cpu"],
                "compiler": r["compiler"],
                "cpus_allowed": r["cpus_allowed"],
                "node_memory_bytes": r["node_memory_bytes"],
                "revision": r["revision"],
                "benchmark_id": r["benchmark_id"],
            }
        )
    return out, len({r["host"] for r in records.values()})


def duration(value, minutes):
    if value >= 3600:
        return f"{value / 3600:.2f} h"
    if minutes and value >= 120:
        return f"{three(value / 60)} min"
    return seconds(value)


def phrase(items):
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]


class Campaign:
    def __init__(self, data, nodes):
        self.data, self.nodes = data, nodes
        cloud = data[data.kind == "cloud"]
        self.cloud, self.same = cloud, data[data.kind == "same"]
        self.reference = data[data.kind == "reference"]
        # Median over the seeds of a size, where all of them returned.
        self.medians = {}
        for (dim, masses, n), group in cloud[cloud.status == "ok"].groupby(["dimension", "masses", "n"]):
            if len(group) == seeds(n):
                self.medians[dim, masses, n] = group.seconds.median()
        self.stopped = {
            (r.kind, r.dimension, r.masses, r.threads) for r in data[data.status == "timeout"].itertuples()
        }
        self.fits = {}
        for dim in range(1, 5):
            for masses in MASS_LABELS:
                sizes = [n for n in SWEEP if (dim, masses, n) in self.medians]
                # A series is the sizes below its first size without a median.
                if sizes != SWEEP[: len(sizes)]:
                    raise ValueError(f"the {dim}D {masses} series has a gap")
                values = [self.medians[dim, masses, n] for n in sizes]
                self.fits[dim, masses] = exponent(np.array(sizes), np.array(values), 100_000)
        self.short = [(dim, masses) for dim in range(1, 5) for masses in MASS_LABELS if (dim, masses, N) not in self.medians]
        if any((dim, masses, SWEEP[-2]) not in self.medians for dim, masses in self.short):
            raise ValueError("a series ends below 30 million points")
        self.hours = LIMIT // 3600

    def sweep(self, dim, masses, n):
        if (dim, masses, n) in self.medians:
            return duration(self.medians[dim, masses, n], True)
        if n == N and ("cloud", dim, masses, 192) in self.stopped:
            return f"> {self.hours} h"
        raise ValueError(f"no time for {dim}D {masses} at {n}")

    def shared(self, n, threads):
        row = self.same[(self.same.n == n) & (self.same.threads == threads)].iloc[0]
        return duration(row.seconds, False) if row.status == "ok" else f"> {self.hours} h"

    def sweep_rows(self, sizes):
        return [
            [f"{n:,}", label] + [self.sweep(dim, masses, n) for dim in range(1, 5)]
            for n in sizes
            for masses, label in MASS_LABELS.items()
        ]

    def shared_rows(self):
        return [[f"{n:,}", self.shared(n, 1), self.shared(n, 16)] for n in (1_000_000, 10_000_000, 50_000_000, N)]

    def million(self):
        """Seconds in the plane at one million points: integer masses, assignment, real masses."""
        return [seconds(self.medians[2, masses, 1_000_000]) for masses in ("integer", "uniform", "random")]

    def stopped_names(self):
        names = [
            f"the {dim}D {MASS_LABELS[masses].lower()} case of the size sweep"
            for kind, dim, masses, _ in sorted(self.stopped)
            if kind == "cloud"
        ]
        return names + [
            f"the test case of network_simplex on {'one thread' if threads == 1 else f'{threads} threads'}"
            for kind, _, _, threads in sorted(self.stopped)
            if kind == "same"
        ]

    def readme(self, text):
        integer, assignment, real = self.million()
        text = edit(
            text,
            r"a million points per cloud in the plane took\n[\d.]+ s with random integer masses, [\d.]+ s for assignment and [\d.]+ s with\nrandom real masses on 192 cores\.",
            lambda _: "a million points per cloud in the plane took\n"
            f"{integer} with random integer masses, {assignment} for assignment and {real} with\n"
            "random real masses on 192 cores.",
        )
        took = [
            f"{self.shared(N, threads)} on {name}"
            for threads, name in ((1, "one thread"), (16, "16 threads"))
            if ("same", 2, "random", threads) not in self.stopped
        ]
        late = [
            name
            for threads, name in ((1, "one thread"), (16, "16 threads"))
            if ("same", 2, "random", threads) in self.stopped
        ]
        sentence = "At 100 million, deblais took " + phrase(took) if took else "At 100 million"
        if late:
            verb = "call" if len(late) == 1 else "calls"
            sentence += f", and the {verb} on {phrase(late)} did not return within {self.hours} hours"
        text = edit(
            text,
            rf"At 100 million[^\n]+?\.(?= \[deblais {re.escape(VERSION)} timings)",
            lambda _: sentence + ".",
        )
        text = update_table(text, SHARED_HEADER, self.shared_rows())
        text = update_table(text, SWEEP_HEADER, self.sweep_rows([1_000_000, N]))
        extent = (
            "Each fit ends at its largest completed size, either 30 million or 100 million points."
            if self.short
            else "All 12 fits extend through 100 million points."
        )
        return edit(
            text,
            r"^Fitting wall time against point count from 100,000 points per cloud .*?$",
            lambda _: "Fitting wall time against point count from 100,000 points per cloud gives exponents from "
            f"{min(self.fits.values()):.2f} to {max(self.fits.values()):.2f} across the 12 dimension and mass combinations. "
            + extent,
        )

    def guide(self, text):
        cloud, same, reference = self.cloud, self.same, self.reference
        names = self.stopped_names()
        late = ""
        if names:
            count = WORDS[len(names)].capitalize()
            verb = "call was" if len(names) == 1 else "calls were"
            late = f" {count} {verb} stopped at 100 million points, after {self.hours} hours: {phrase(names)}."
        text = edit(
            text,
            rf"^The deblais {re.escape(VERSION)} campaign measured .*?(?= \[Per-run data\])",
            lambda _: f"The deblais {VERSION} campaign measured {(cloud.status == 'ok').sum()} size-sweep timings and "
            f"{(same.status == 'ok').sum()} deblais timings on the test case of network_simplex, "
            f"up to 100 million points per cloud. Every completed deblais run reported an optimal plan.{late} "
            f"The CSV also records the {len(reference)} calls of network_simplex on this test case, "
            "each with the status that it reported, and the peak resident memory of every call.",
        )
        text = update_table(text, SHARED_HEADER, self.shared_rows())
        # The paragraph that follows the table names these sizes.
        infeasible = {
            threads: sorted(reference[(reference.threads == threads) & (reference.solver_status == "INFEASIBLE")].n)
            for threads in (1, 16)
        }
        if infeasible[1] != infeasible[16] or infeasible[1] != [2_000, 10_000, 50_000, 100_000]:
            raise ValueError(f"network_simplex reported INFEASIBLE at {infeasible}: update docs/performance.md")
        if "It reported `INFEASIBLE` at 2,000, 10,000, 50,000\nand 100,000 points on both thread counts." not in text:
            raise ValueError("The paragraph on the statuses of network_simplex has changed")
        if self.short:
            ends = [f"{dim}D {MASS_LABELS[masses].lower()}" for dim, masses in self.short]
            extent = f"The {phrase(ends)} {'series ends' if len(ends) == 1 else 'series end'} at 30 million points."
        else:
            extent = "All 12 series reach 100 million points."
        text = edit(
            text,
            r"(?<=using the median at each completed size from 100,000 through 100 million points\. ).*$",
            lambda _: extent,
        )
        text = update_table(
            text,
            EXPONENT_HEADER,
            [[dim] + [f"{self.fits[dim, masses]:.2f}" for masses in MASS_LABELS] for dim in range(1, 5)],
        )
        text = update_table(text, SWEEP_HEADER, self.sweep_rows([100_000, 1_000_000, 10_000_000, N]))
        peaks = cloud[(cloud.n == N) & (cloud.status == "ok") & (cloud.dimension > 1)].peak_memory_mb
        text = edit(
            text,
            r"^At 100 million points per cloud, the peak resident memory of the size-sweep calls .*$",
            lambda _: "At 100 million points per cloud, the peak resident memory of the size-sweep calls that returned "
            f"in dimensions 2 to 4 ranged from {memory(peaks.min())} to {memory(peaks.max())}.",
        )
        jobs = sorted(set(self.data.job))
        compilers = set(self.data.compiler)
        if len(compilers) != 1 or jobs != list(range(jobs[0], jobs[-1] + 1)):
            raise ValueError("One compiler and consecutive jobs expected")
        text = edit(
            text,
            r"^The size sweep of December 2026 used .*?(?= Each instance has equally many)",
            lambda _: f"The size sweep of December 2026 used the deblais {VERSION} headers, GCC {compilers.pop()} and "
            f"`-O3 -march=native -fopenmp` on {WORDS[self.nodes]} dual-socket AMD EPYC 9655 nodes (192 physical cores each). "
            f"Jobs {jobs[0]} to {jobs[-1]} ran it in automatic mode with `OMP_PLACES=cores` and `OMP_PROC_BIND=spread`, "
            f"and stopped a call that had not returned after {self.hours} hours.",
        )
        integer, assignment, real = self.million()
        text = edit(
            text,
            r"In 2D at one million points, the integer case took [^\n]*?\.$",
            lambda _: f"In 2D at one million points, the integer case took {integer}, assignment {assignment} "
            f"and the real-mass case {real}.",
        )
        return update_table(
            text,
            LINE_HEADER,
            [[f"{n:,}"] + [self.sweep(1, masses, n) for masses in MASS_LABELS] for n in (1_000_000, 10_000_000, N)],
        )


def main():
    records, nodes = rows()
    with TemporaryDirectory(dir=".") as name:
        stage = Path(name)
        (stage / CSV.parent).mkdir(parents=True)
        with (stage / CSV).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        data = pd.read_csv(stage / CSV, float_precision="round_trip")
        campaign = Campaign(data, nodes)
        (stage / "README.md").write_text(campaign.readme(Path("README.md").read_text()))
        (stage / "docs/performance.md").write_text(campaign.guide(Path("docs/performance.md").read_text()))
        out = stage / "docs/perf"
        out.mkdir()
        render_clouds(data, out)
        for path in stage.rglob("*"):
            if path.is_file():
                path.replace(path.relative_to(stage))
    ends = data[(data.n == N) & (data.kind != "reference")]
    print(
        f"{len(data)} calls, {(ends.status == 'ok').sum()} of the {len(ends)} at 100 million points returned; "
        f"exponents from {min(campaign.fits.values()):.2f} to {max(campaign.fits.values()):.2f}"
    )


if __name__ == "__main__":
    main()
