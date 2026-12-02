"""Reproduce the DOTmark figure and print the paper's timing and accuracy summaries."""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER.parent / "dotmark"
SIDES = (32, 64, 128, 256, 512)
THREADS = (1, 16)


def read_records(path, fields):
    records = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = tuple(row[field] for field in fields)
        if key in records:
            raise ValueError(f"Repeated configuration: {key}")
        records[key] = row
    return records


def main():
    cpu = read_records(DATA / "raymapr/cpu.jsonl",
                       ("method", "group", "first", "second", "n", "threads"))
    gpu = read_records(DATA / "gpu/measurements.jsonl",
                       ("method", "group", "first", "second", "n"))
    groups = sorted({key[1] for key in cpu if key[0] == "deblais"})
    assert len(groups) == 10
    assert sum(k[0] == "deblais" for k in cpu) == 4500
    pairs = list(itertools.combinations(range(1001, 1011), 2))
    sample = json.loads((DATA / "subset.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
    positions = np.arange(len(SIDES))
    for threads, color, marker in [(1, "#205645", "o"), (16, "#b45326", "s")]:
        distributions = []
        for side in SIDES:
            rows = [cpu["deblais", g, i, j, side, threads] for g in groups for i, j in pairs]
            assert all(r["solver_status"] == "optimal" and r["status"] == "returned" for r in rows)
            times = np.array([r["seconds"] for r in rows])
            distributions.append(np.percentile(times, (10, 50, 90)))
            single = [cpu["deblais", g, i, j, side, 1]["seconds"] for g in groups for i, j in pairs]
            print(side, threads, "q10 median q90", *distributions[-1], "paired speedup", np.median(single/times))
        low, mid, high = np.array(distributions).T
        axes[0].fill_between(positions, low, high, color=color, alpha=0.15, linewidth=0)
        axes[0].plot(positions, mid, color=color, marker=marker, label=f"{threads} thread" + ("s" if threads != 1 else ""))
    axes[0].set(yscale="log", xticks=positions, xticklabels=SIDES, xlabel="Grid side (pixels)", ylabel="Solve time (s)")
    axes[0].legend(frameon=False, fontsize=8)

    for index, g in enumerate(groups):
        rows = [cpu["deblais", g, i, j, 512, 1] for i,j in pairs]
        data = [r["seconds"] for r in rows]
        lo, med, hi = np.percentile(data, [10, 50, 90])
        axes[1].hlines(index, lo, hi, color="#205645", linewidth=1.8)
        axes[1].plot(med, index, "o", markersize=3, color="#205645")
        axes[1].plot(max(data), index, "|", color="#98401c", markersize=7)
    axes[1].set(yticks=np.arange(len(groups)), yticklabels=groups, xlabel="One-core solve time at side 512 (s)", xlim=(0,57))
    axes[1].invert_yaxis()
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=7.5)
    fig.savefig(PAPER / "dotmark.pdf", metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

    widths = []
    for g,n,(i,j) in itertools.product(sample["groups"],sample["sizes"],sample["pairs"]):
        ref = gpu["reference",g,i,j,n]
        assert ref["outcome"] == "returned" and ref["status"] == "optimal"
        assert ref["negative_mass"] == 0
        widths.append((ref["cost"] - ref["lower"]) + 2*(1-1/n)**2 * ref["marginal_l1"])
        print(g, n, "reference cost, shifted gap, marginal L1", ref["cost"], ref["cost"]-ref["lower"], ref["marginal_l1"])
        for method in ("halo","hot"):
            r = gpu[method,g,i,j,n]
            print(method, r["seconds"], "raw cost, relative difference, marginal L1", r["cost"], abs(r["cost"]/ref["cost"]-1), r["marginal_l1"])
        hot = gpu["hot", g, i, j, n]
        print("HOT reduced KKT, logged objective in grid units, recovered cost",
              hot["kkt"], hot["reported_pixel_cost"] / n**2, hot["cost"])
        for method in ("deblais","gridot","bspot","network_simplex","matryoshka","shielding"):
            for t in THREADS:
                r=cpu[method,g,i,j,n,t]
                print(method,t,r["status"],r.get("seconds"),r.get("cost"))
    print("Largest width after marginal repair and dual shift:", max(widths))


if __name__ == "__main__":
    main()
