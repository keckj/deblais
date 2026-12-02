"""Replot the December 2 snapshot and print the matched reference timings."""
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
revision = (root / "revision").read_text().strip()
rows = [json.loads(line) for line in (root / "measurements.jsonl").read_text().splitlines()]
assert all(r["revision"] == revision and "EPYC 9655" in r["cpu"] for r in rows)

# Join the frozen journal to the published per-run table, including unsuccessful
# reference attempts whose time and cost are recorded only in their raw stdout.
def record_key(row):
    return (row["kind"], int(row["dimension"]), row["masses"], int(row["n"]),
            int(row["threads"]), int(row["seed"]))


table_path = root.parents[3] / "docs/data/point-clouds-1.2.1.csv"
with table_path.open() as stream:
    published_rows = [r for r in csv.DictReader(stream) if int(r["dimension"]) >= 2]
published = {record_key(r): r for r in published_rows}
journal_keys = {record_key(r) for r in rows}
assert journal_keys == published.keys()
assert len(rows) == len(journal_keys) == len(published_rows) == 267
for row in rows:
    entry = published[record_key(row)]
    for field in ("status", "revision", "benchmark_id", "host", "job", "compiler"):
        assert str(row[field]) == entry[field]
    if row["kind"] == "reference":
        match = re.search(r"^  time=([\d.eE+-]+)s.*?status=(\d+) cost=([\d.eE+-]+)",
                          row["output"], re.MULTILINE | re.DOTALL)
        assert match is not None
        seconds, code, cost = match.groups()
        assert entry["solver_status"] == {"0": "INFEASIBLE", "1": "OPTIMAL"}[code]
        assert (code == "1") == (row["status"] == "ok")
        if row["status"] == "ok":
            assert (row["seconds"], row["cost"]) == (float(seconds), float(cost))
    else:
        seconds, cost = row["seconds"], row["cost"]
        assert row["output"].strip().endswith("optimal") and entry["solver_status"] == "optimal"
    assert row["returncode"] == 0
    assert (float(seconds), float(cost)) == (float(entry["seconds"]), float(entry["cost"]))

cloud = defaultdict(dict)
comparisons = {}
for r in rows:
    key = r["dimension"], r["masses"], r["n"]
    if r["kind"] == "cloud":
        assert r["threads"] == 192 and r["seed"] not in cloud[key]
        if r["status"] == "ok":
            assert r["returncode"] == 0 and r["output"].strip().endswith("optimal")
            cloud[key][r["seed"]] = r["seconds"]
    else:
        comparisons[r["kind"], r["n"], r["threads"]] = r

fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), sharex=True, sharey=True)
styles = [("uniform", "Equal masses", "#155d55", "o"),
          ("integer", "Integer masses", "#9b421e", "^"),
          ("random", "Real masses", "#315a9e", "s")]
for dim, ax in zip((2, 3, 4), axes):
    for mode, label, colour, marker in styles:
        points = []
        for (d, m, n), seeds in sorted(cloud.items()):
            if (d, m) != (dim, mode):
                continue
            count = 3 if n <= 300000 else 2 if n <= 3000000 else 1
            if set(seeds) == set(range(1, count + 1)):
                points.append((n, statistics.median(seeds.values()), min(seeds.values()), max(seeds.values())))
        n, times, fastest, slowest = zip(*points)
        ax.vlines(n, fastest, slowest, color=colour, linewidth=.9)
        ax.plot(n, times, label=label, color=colour, marker=marker, markersize=3, linewidth=1.2)
    ax.set(title=f"{dim} dimensions", xlabel="Sites per cloud", xscale="log", yscale="log")
    ax.set_xlim(6e2, 1.8e8)
    ax.set_xticks([1e3, 1e5, 1e7, 1e8])
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
axes[0].set_ylabel("Solver time (s)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.subplots_adjust(left=.10, right=.985, bottom=.33, top=.87, wspace=.12)
fig.savefig(root.parents[1] / "cluster-121.pdf", metadata={"CreationDate": None, "ModDate": None})
for (kind, n, threads), ref in sorted(comparisons.items()):
    if kind == "reference" and ref["status"] == "ok":
        other = comparisons["same", n, threads]
        assert other["status"] == "ok"
        print(n, threads, other["seconds"], ref["seconds"], abs(other["cost"] - ref["cost"]))
