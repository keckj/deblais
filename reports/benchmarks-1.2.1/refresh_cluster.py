"""Refresh the 100M endpoints of the published 1.2.1 Cluster campaign.

Run from the repository root to fetch the finished jobs and update the CSV,
README, guide and figures.

    python reports/benchmarks-1.2.1/refresh_cluster.py --sync

Pass a local directory of Cluster result JSONs to work offline.
"""

import argparse
import csv
import io
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from figures import exponent, render_clouds

N = 100_000_000
REVISION = "b0820fa84d9f7ad77c17b9ac593027879cb7520a"
MASS_LABELS = {
    "uniform": "Assignment",
    "integer": "Integer masses",
    "random": "Real masses",
}
DATA = Path("docs/data")
CSV = DATA / "point-clouds-1.2.1.csv"


def key(row):
    return (
        row["kind"],
        int(row["n"]),
        int(row["dimension"]),
        row["masses"],
        int(row["threads"]),
        int(row["seed"]),
    )


def collect(raw_dir):
    with CSV.open() as f:
        reader = csv.DictReader(f)
        rows = {key(row): row for row in reader}
        fields = reader.fieldnames
    binaries = {row["kind"]: row["benchmark_id"] for row in rows.values()}
    for path in sorted(raw_dir.glob(f"*-{N}-*.json")):
        row = json.loads(path.read_text())
        kind, size, dim, masses, threads, seed = entry = key(row)
        name = f"{kind}-{size}-{dim}-{masses}-{seed}-{threads}.json"
        valid = (
            kind == "cloud"
            and 1 <= dim <= 4
            and masses in MASS_LABELS
            and threads == 192
            and seed == 1
        ) or (
            kind == "same"
            and dim == 2
            and masses == "random"
            and threads in (1, 16)
            and seed == 0
        )
        if (
            not valid
            or path.name != name
            or size != N
            or row["revision"] != REVISION
            or row["benchmark_id"] != binaries[kind]
            or "9655" not in row["cpu"]
        ):
            raise ValueError(f"{path}: unexpected campaign or instance")
        if row["status"] == "ok":
            if (
                row["returncode"] != 0
                or not row["output"].rstrip().endswith(" optimal")
                or not math.isfinite(row["seconds"])
                or row["seconds"] <= 0
                or not math.isfinite(row["cost"])
            ):
                raise ValueError(f"{path}: invalid timing or solver status")
            row["solver_status"] = "optimal"
        elif row["status"] == "error":
            row["solver_status"] = (
                "stalled" if row["output"].rstrip().endswith(" stalled") else "error"
            )
        else:
            raise ValueError(f"{path}: unknown status {row['status']}")
        result = {field: str(row.get(field, "")) for field in fields}
        if entry in rows and rows[entry]["status"] == "ok" and result != rows[entry]:
            raise ValueError(f"{path}: conflicts with a published successful run")
        rows[entry] = result
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[k] for k in sorted(rows))
    return output.getvalue()


def phrase(items):
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]


def update_text(path, data):
    text = path.read_text()
    cloud = data[data.kind == "cloud"]
    same = data[data.kind == "same"]
    medians = (
        cloud[cloud.status == "ok"]
        .groupby(["dimension", "masses", "n"])
        .seconds.median()
    )
    fits = {}
    for pair, group in medians.groupby(level=[0, 1]):
        sizes = group.index.get_level_values("n").to_numpy()
        fits[pair] = exponent(sizes, group.to_numpy(), 100_000)
    ends = data[(data.n == N) & data.kind.isin(["same", "cloud"])]

    def cell(kind, dim, mode, threads):
        match = ends[
            (ends.kind == kind)
            & (ends.dimension == dim)
            & (ends.masses == mode)
            & (ends.threads == threads)
        ]
        if match.empty:
            return "Pending"
        row = match.iloc[0]
        if row.status != "ok":
            return row.solver_status.capitalize()
        if row.seconds >= 3600:
            return f"{row.seconds / 3600:.2f} h"
        if row.seconds >= 120 and kind == "cloud":
            return f"{row.seconds / 60:.3g} min"
        return f"{row.seconds:.3g} s"

    def substitute(pattern, replacement):
        nonlocal text
        text, count = re.subn(pattern, lambda _: replacement, text, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"{path}: expected one match for {pattern}, found {count}")

    for mass, label in MASS_LABELS.items():
        values = [cell("cloud", d, mass, 192) for d in range(1, 5)]
        prefix = f"| 100,000,000 | {label} |"
        substitute(
            "^" + re.escape(prefix) + ".*$", prefix + " " + " | ".join(values) + " |"
        )
    one, sixteen = (cell("same", 2, "random", t) for t in (1, 16))
    substitute(
        r"^\| 100,000,000 \| — \| — \|.*$",
        f"| 100,000,000 | — | — | {one} | {sixteen} |",
    )
    short = [
        (d, m)
        for d in range(1, 5)
        for m in MASS_LABELS
        if (d, m, N) not in medians.index
    ]
    if path.name == "README.md":
        timings = [
            f"{value} on {threads}"
            for value, threads in ((one, "one thread"), (sixteen, "16 threads"))
            if value not in ("Pending", "Stalled", "Error")
        ]
        substitute(
            r"At 100 million, deblais took [^\n]+?\.(?= \[Historical)",
            "At 100 million, deblais took " + phrase(timings) + ".",
        )
        extent = (
            "Each fit ends at its largest completed size, either 30 million or 100 million points."
            if short
            else "All 12 fits extend through 100 million points."
        )
        substitute(
            r"^Fitting wall time against point count from 100,000 points per cloud .*?$",
            f"Fitting wall time against point count from 100,000 points per cloud gives exponents from "
            f"{min(fits.values()):.2f} to {max(fits.values()):.2f} across the 12 dimension and mass combinations. "
            + extent,
        )
    else:
        count = 332 - len(cloud) - len(same)
        words = ["", "one", "two", "three", "four"]
        pending = ""
        if count:
            pending = (
                " The remaining case has"
                if count == 1
                else f" The {words[count]} remaining cases have"
            )
            pending += " 100 million points per cloud."
        failed = (cloud.status != "ok").sum() + (same.status != "ok").sum()
        status = "Every completed deblais run reported an optimal plan."
        noun = "timings"
        if failed:
            runs = "run" if failed == 1 else "runs"
            status = f"{failed} deblais {runs} did not return an optimal plan."
            noun = "outcomes"
        substitute(
            r"^The deblais 1\.2\.1 campaign on Cluster .*?(?= The December CSV)",
            f"The deblais 1.2.1 campaign on Cluster has returned {len(cloud)} of 300 size-sweep {noun} and "
            f"{len(same)} of 32 deblais {noun} for the comparison with network_simplex. {status}{pending}",
        )
        for dim in range(1, 5):
            prefix = f"| {dim} | "
            substitute(
                "^" + re.escape(prefix) + r"[\d.]+ \| [\d.]+ \| [\d.]+ \|$",
                prefix + " | ".join(f"{fits[dim, m]:.2f}" for m in MASS_LABELS) + " |",
            )
        old_short = [(2, "uniform"), (4, "integer"), (4, "random")]
        if short == old_short:
            extent = "The 2D assignment and the 4D integer- and real-mass series currently end at 30 million."
        elif short:
            names = [f"{d}D {MASS_LABELS[m].lower()}" for d, m in short]
            subject = "series ends" if len(names) == 1 else "series end"
            extent = f"The {phrase(names)} {subject} at 30 million points."
        else:
            extent = "All 12 series reach 100 million points."
        substitute(
            r"(?<=using the median at each completed size from 100,000 through 100 million points\. ).*$",
            extent,
        )
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw_dir",
        type=Path,
        nargs="?",
        default=Path.home() / ".local/state/deblais/cluster-1.2.1/raw",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="retrieve the finished 100M result JSONs from Cluster",
    )
    args = parser.parse_args()
    if args.sync:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
        remote = f"cluster-cpu:ns_bench/readme-release-121/{REVISION}/results/"
        subprocess.run(
            [
                "rsync",
                "-a",
                "--include=*-100000000-*.json",
                "--exclude=*",
                remote,
                str(args.raw_dir) + "/",
            ],
            check=True,
        )
    if not args.raw_dir.is_dir():
        parser.error(f"{args.raw_dir} is not a directory")
    content = collect(args.raw_dir)
    data = pd.read_csv(io.StringIO(content), float_precision="round_trip")
    docs = [Path("README.md"), Path("docs/performance.md")]
    with tempfile.TemporaryDirectory(dir="docs") as temp:
        stage = Path(temp)
        for doc in docs:
            update_text(
                doc, data
            )  # Check the expected paragraphs before replacing files.
        if content != CSV.read_text():
            historical = pd.read_csv(DATA / "network-simplex-cluster-2026-11-28.csv")
            render_clouds(data, historical, stage)
            (stage / CSV.name).write_text(content)
            for img in stage.glob("*.png"):
                os.replace(img, Path("docs/perf") / img.name)
            os.replace(stage / CSV.name, CSV)
        for doc in docs:
            text = update_text(doc, data)
            if text != doc.read_text():
                (stage / doc.name).write_text(text)
                os.replace(stage / doc.name, doc)
    endpoints = data[(data.n == N) & data.kind.isin(["same", "cloud"])]
    print(f"{len(data)} recorded Cluster runs, {len(endpoints)}/14 endpoints at 100M")


if __name__ == "__main__":
    main()
