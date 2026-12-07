"""Publish the comparison of deblais 1.2.3 with network_simplex and POT on planar clouds.

Run at the repository root:

    python reports/benchmarks-1.2.1/refresh_comparison.py

The records are the two campaigns of reports/deblais/reproduction: bonneel
(network_simplex and deblais, one and sixteen threads) and pot (the lazy
exact solver of POT on one thread, and deblais again), and its memory pass
(deblais once more, for its peak resident memory). All ran on the same 42
instances, each call alone on a dual-socket AMD EPYC 9655 node. The published
file names the hardware, never the hosts.
"""

import csv
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from figures import comparison_medians, comparison_rows, render_comparison

VERSION = "1.2.3"
REVISION = "a7afa606a61caa0bba17c0b50a5d0f0111283b9f"
RECORDS = Path("reports/deblais/reproduction")
CSV = Path(f"docs/data/comparison-{VERSION}.csv")
SIZES = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
FAMILIES = ["shared", "distinct"]
SEEDS = [0, 1, 2]
# Campaign directory: published campaign name and (record kind, method, thread counts).
CAMPAIGNS = {
    "bonneel": ("network_simplex", [("bonneel", "network_simplex", (1, 16)), ("deblais", "deblais", (1, 16))]),
    "pot": ("pot", [("pot", "pot_lazy", (1,)), ("deblais", "deblais", (1, 16))]),
    "memory": ("memory", [("deblais", "deblais", (1, 16))]),
}
FIELDS = [
    "campaign", "solver", "method", "hardware", "family", "n", "seed", "instance",
    "threads", "status", "solver_status", "seconds", "setup_seconds", "peak_memory_mb",
    "cost", "job", "software", "revision",
]
COLUMNS = [("network_simplex", 1), ("network_simplex", 16), ("pot_lazy", 1), ("deblais", 1), ("deblais", 16)]
# Columns of the memory table: method and thread counts whose largest peak is shown.
MEMORY = [("network_simplex", (1, 16)), ("pot_lazy", (1,)), ("deblais", (1,)), ("deblais", (16,))]
HEADER = (
    "| Points per cloud | network_simplex, 1 thread | network_simplex, 16 threads "
    f"| POT lazy, 1 thread | deblais {VERSION}, 1 thread | deblais {VERSION}, 16 threads |"
)
MEMORY_HEADER = "| Points per cloud | network_simplex | POT lazy |"


def rows():
    out = []
    for directory, (campaign, methods) in CAMPAIGNS.items():
        records = {}
        for line in (RECORDS / directory / "measurements.jsonl").read_text().splitlines():
            r = json.loads(line)
            key = (r["kind"], r["family"], r["n"], r["seed"], r["threads"])
            if key in records:
                raise ValueError(f"{directory}: {key} is recorded twice")
            records[key] = r
        expected = [
            (kind, method, family, n, seed, threads)
            for kind, method, counts in methods
            for family in FAMILIES
            for n in SIZES
            for seed in SEEDS
            for threads in counts
        ]
        if len(expected) != len(records):
            raise ValueError(f"{directory}: {len(records)} records for {len(expected)} scheduled calls")
        for kind, method, family, n, seed, threads in expected:
            r = records[kind, family, n, seed, threads]
            if (
                r["status"] != "ok"
                or r["solver_status"] != "optimal"
                or r["returncode"] != 0
                or r["reported_threads"] != threads
                or r["revision"] != REVISION
                or "EPYC 9655" not in r["cpu"]
                or r["cpus_allowed"] != 192
            ):
                raise ValueError(f"{directory}: unexpected record for {kind} {family} {n} {seed} {threads}")
            if kind == "deblais" and f"deblais version={VERSION} " not in r["output"]:
                raise ValueError(f"{directory}: a deblais call did not run {VERSION}")
            if campaign == "memory" and r["floor_maxrss_kb"] != 0:
                raise ValueError(f"{directory}: the launcher adds {r['floor_maxrss_kb']} KiB to a peak")
            # Linux carries the peak resident memory of a process across exec. The
            # drivers of the two timing campaigns started deblais themselves, so its
            # calls there never report less than the driver held: the pass whose
            # launcher starts the program gives its peaks.
            own_peak = kind != "deblais" or campaign == "memory"
            if kind == "pot":
                solver = f"POT {r['pot']} lazy"
                software = f"POT {r['pot']}, CPython {r['python']}, NumPy {r['numpy']}, SciPy {r['scipy']}"
            else:
                solver = f"deblais {VERSION}" if kind == "deblais" else "network_simplex"
                software = f"g++ {r['compiler']} {r['flags']}"
            out.append(
                {
                    "campaign": campaign,
                    "solver": solver,
                    "method": method,
                    "hardware": f"2 × {r['cpu']}",
                    "family": family,
                    "n": n,
                    "seed": seed,
                    "instance": r["instance"],
                    "threads": threads,
                    "status": r["status"],
                    "solver_status": r["solver_status"],
                    "seconds": r["seconds"],
                    "setup_seconds": r.get("setup_seconds", ""),
                    # Peak resident memory of the process, in units of 10^6 bytes.
                    "peak_memory_mb": r["maxrss_kb"] * 1024 / 1e6 if own_peak else "",
                    "cost": r["cost"],
                    "job": r["job"],
                    "software": software,
                    "revision": r["revision"],
                }
            )
    return out


def check(data):
    """Each instance has one generator hash and one optimal cost for every solver."""
    worst = 0.0
    for _, group in data.groupby(["family", "n", "seed"]):
        if group.instance.nunique() != 1:
            raise ValueError("Two programs did not build the same instance")
        worst = max(worst, (group.cost.max() - group.cost.min()) / group.cost.min())
    if worst > 1e-12:
        raise ValueError(f"Costs differ by {worst:.2e} relatively")
    return worst


def three(value):
    """Three significant digits, with their zeros."""
    return f"{value:,.0f}" if value >= 999.5 else format(value, "#.3g").rstrip(".")


def seconds(value):
    return f"{three(value)} s"


def memory(megabytes):
    return f"{three(megabytes / 1000)} GB" if megabytes >= 999.5 else f"{three(megabytes)} MB"


def edit(text, pattern, repl):
    value, hits = re.subn(pattern, repl, text, flags=re.MULTILINE)
    if hits != 1:
        raise ValueError(f"Expected to update one section matching {pattern!r}, found {hits}")
    return value


def update_table(text, header, rows, heading=None):
    """Replace the rows of the table with this header, the first one after `heading` if given."""
    before = rf"^{re.escape(heading)}\n(?:(?!#)[^\n]*\n)*?" if heading else "^"
    pattern = rf"({before}{re.escape(header)}[^\n]*\n\| ---[^\n]*\n)(?:\|[^\n]*\n)+"
    body = "".join("| " + " | ".join(map(str, row)) + " |\n" for row in rows)
    return edit(text, pattern, lambda m: m[1] + body)


def peak(data, method, threads, n):
    """Largest peak resident memory over the calls of a method at one size, in MB."""
    kept = data[data.peak_memory_mb.notna()]
    if set(kept[kept.method.eq("deblais")].campaign) != {"memory"}:
        raise ValueError("The peaks of deblais are those of the memory pass")
    return kept[kept.method.eq(method) & kept.threads.isin(threads) & kept.n.eq(n)].peak_memory_mb.max()


def documents(data):
    medians = comparison_medians(data)

    def times(family, sizes):
        return [
            [f"{n:,}"] + [seconds(medians[method, family, threads, n]) for method, threads in COLUMNS]
            for n in sizes
        ]

    docs = {}
    path = Path("docs/performance.md")
    text = path.read_text()
    text = update_table(text, HEADER, times("distinct", SIZES), "### Two independent clouds")
    text = update_table(text, HEADER, times("shared", SIZES), "### The same points on both sides")
    text = update_table(
        text,
        MEMORY_HEADER,
        [[f"{n:,}"] + [memory(peak(data, method, threads, n)) for method, threads in MEMORY] for n in SIZES],
    )
    docs[path] = text
    path = Path("README.md")
    docs[path] = update_table(path.read_text(), HEADER, times("distinct", [1_000, 10_000, 100_000]))
    return docs


def report(data, worst):
    """Print the figures quoted in the prose of the README and of the guide."""
    medians = comparison_medians(data)
    setup = data[data.method.eq("network_simplex") & data.n.eq(100_000)].setup_seconds.median()
    print(f"{len(data)} calls, largest relative cost difference {worst:.1e}")
    for family in FAMILIES:
        ours = medians["deblais", family]
        for method, threads in (("network_simplex", 1), ("network_simplex", 16), ("pot_lazy", 1)):
            ratio = medians[method, family, threads] / ours[threads]
            print(f"{family}: {method} on {threads} over deblais on {threads}: {ratio.min():.3g} to {ratio.max():.4g}")
    again = data[data.method.eq("deblais")].groupby(["campaign", "family", "threads", "n"]).seconds.median()
    drift = (again["pot"] / again["network_simplex"] - 1).abs()
    print(f"deblais medians of the two campaigns differ by at most {drift[drift.index.get_level_values('n') >= 10_000].max():.1%} from 10,000 points")
    print(f"network_simplex set-up at 100,000: median {setup:.3g} s")
    for method, threads in MEMORY:
        print(f"peak of {method} on {threads} at 100,000: {memory(peak(data, method, threads, 100_000))}")
    for family in FAMILIES:
        for method, threads in COLUMNS:
            d = medians[method, family, threads]
            slope = math.log(d[100_000] / d[20_000]) / math.log(5)
            print(f"{family}: slope of {method} on {threads} between 20,000 and 100,000: {slope:.2f}")


def main():
    records = rows()
    with TemporaryDirectory(dir=".") as name:
        stage = Path(name)
        (stage / CSV.parent).mkdir(parents=True)
        with (stage / CSV).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        data = pd.read_csv(stage / CSV, float_precision="round_trip")
        worst = check(data)
        for path, contents in documents(data).items():
            (stage / path).parent.mkdir(parents=True, exist_ok=True)
            (stage / path).write_text(contents)
        out = stage / "docs/perf"
        out.mkdir()
        render_comparison(data, out)
        for path in stage.rglob("*"):
            if path.is_file():
                path.replace(path.relative_to(stage))
    report(data, worst)


if __name__ == "__main__":
    main()
