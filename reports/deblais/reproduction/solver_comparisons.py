"""Draw matched solver comparisons from the DOTmark journals for the software paper."""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np

from dotmark import DATA, PAPER, read_records

CPU = ("deblais", "gridot", "network_simplex", "matryoshka", "shielding")
STYLES = {
    "deblais": ("deblais, 1 thread", "#155d55", "o"),
    "deblais16": ("deblais, 16 threads", "#228577", "D"),
    "gridot": ("GridOT", "#315a9e", "s"),
    "network_simplex": ("Bonneel simplex", "#815a32", "^"),
    "matryoshka": ("MatryoshkaIIO", "#974e82", "v"),
    "shielding": ("R shielding", "#626771", "P"),
    "bspot": ("BSP-OT", "#b56b12", "X"),
    "halo": ("HALO", "#a22c36", "*"),
    "hot": ("HOT", "#4e367e", "h"),
}
SIDES = (32, 64, 128, 256, 512)
GROUPS = ("WhiteNoise", "Shapes", "CauchyDensity", "ClassicImages", "GRFmoderate")
FLOOR = 1e-12


def finish(fig, name):
    fig.savefig(PAPER / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def resolution_plot(cpu):
    fig, ax = plt.subplots(figsize=(6.75, 2.65))
    for method in CPU:
        label, color, marker = STYLES[method]
        records = [cpu[method, "WhiteNoise", 1001, 1002, n, 1] for n in SIDES]
        for side, record in zip(SIDES, records, strict=True):
            result = (
                record["seconds"]
                if record["status"] == "returned"
                else record["status"]
            )
            print("WhiteNoise, one core", side, method, result)
        # NaN terminates a line at an unavailable measurement.
        seconds = [
            r["seconds"] if r["status"] == "returned" else np.nan for r in records
        ]
        ax.plot(
            SIDES,
            seconds,
            color=color,
            marker=marker,
            label=label,
            markersize=4,
            lw=1.5,
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Image side (pixels)",
        ylabel="Elapsed time (s)",
    )
    ax.set_xticks(SIDES, [str(n) for n in SIDES])
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.12, right=0.72, bottom=0.23, top=0.96)
    finish(fig, "exact-solvers.pdf")

    for n in (64, 128, 256, 512):
        ratios = []
        for group in GROUPS:
            a = cpu["deblais", group, 1001, 1002, n, 1]
            b = cpu["gridot", group, 1001, 1002, n, 1]
            assert a["status"] == b["status"] == "returned"
            ratios.append(b["seconds"] / a["seconds"])
        print(
            n,
            "five paired GridOT/deblais time ratios, wins",
            np.min(ratios),
            np.median(ratios),
            np.max(ratios),
            sum(r > 1 for r in ratios),
        )


def tradeoff_plot(cpu, gpu):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), sharey=True)
    handles = {}
    for col, n in enumerate((128, 512)):
        key = ("WhiteNoise", 1001, 1002, n)
        ref = gpu[("reference", *key)]
        assert (
            ref["status"] == "optimal"
            and ref["outcome"] == "returned"
            and ref["cost"] > 0
        )
        measured = [(method, cpu[(method, *key, 1)]) for method in (*CPU, "bspot")]
        measured.append(("deblais16", cpu[("deblais", *key, 16)]))
        measured.extend((method, gpu[(method, *key)]) for method in ("halo", "hot"))
        by_axis = defaultdict(list)
        for method, row in measured:
            if (row.get("outcome") or row.get("status")) != "returned":
                continue
            err = abs(row["cost"] - ref["cost"]) / ref["cost"]
            print(
                n,
                method,
                "time, relative cost difference, marginal L1:",
                row["seconds"],
                err,
                row["marginal_l1"],
            )
            label, color, marker = STYLES[method]
            for j, value in enumerate((err, row["marginal_l1"])):
                ax = axes[j, col]
                xpos = max(FLOOR, value)
                handles[method] = ax.scatter(
                    xpos,
                    row["seconds"],
                    label=label,
                    c=color,
                    marker=marker,
                    s=40 if method == "halo" else 27,
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=3,
                )
                other_error = row["marginal_l1"] if j == 0 else err
                if other_error <= 1e-6:
                    by_axis[j].append((xpos, row["seconds"]))
        for j, measure in enumerate(
            ("Relative raw-cost discrepancy", "Maximum marginal L1 error")
        ):
            ax = axes[j, col]
            xs, ys = zip(*sorted(by_axis[j]))
            best = np.minimum.accumulate(ys)
            right = 1e4 if j == 0 else 1.0
            ax.step(
                [*xs, right],
                [*best, best[-1]],
                where="post",
                color="#73777a",
                lw=0.9,
                ls="--",
                zorder=1,
            )
            ax.set(
                xscale="log",
                yscale="log",
                xlim=(3.5e-13, right),
                ylim=(0.005, 350),
                xlabel=measure,
            )
            ticks = [FLOOR, 1e-8, 1e-4, 1] + ([1e4] if j == 0 else [])
            ax.set_xticks(
                ticks,
                [r"$\leq10^{-12}$", r"$10^{-8}$", r"$10^{-4}$", "1"]
                + ([r"$10^4$"] if j == 0 else []),
            )
            ax.axvspan(3.5e-13, FLOOR * 2, color="#ebeeee", zorder=0)
            ax.grid(axis="y", alpha=0.16)
            ax.tick_params(labelsize=8)
            ax.spines[["right", "top"]].set_visible(False)
            if col == 0:
                ax.set_ylabel("Elapsed time (s)")
        axes[0, col].set_title(f"WhiteNoise, {n} × {n}", fontsize=10)
    order = [m for m in STYLES if m in handles]
    fig.legend(
        [handles[m] for m in order],
        [STYLES[m][0] for m in order],
        loc="lower center",
        frameon=False,
        ncol=5,
        fontsize=7.7,
        handletextpad=0.15,
        columnspacing=0.7,
    )
    fig.subplots_adjust(
        left=0.10, right=0.97, top=0.93, bottom=0.19, wspace=0.13, hspace=0.55
    )
    finish(fig, "time-precision.pdf")


if __name__ == "__main__":
    cpu = read_records(
        DATA / "raymapr/cpu.jsonl",
        ("method", "group", "first", "second", "n", "threads"),
    )
    gpu = read_records(
        DATA / "gpu/measurements.jsonl", ("method", "group", "first", "second", "n")
    )
    resolution_plot(cpu)
    tradeoff_plot(cpu, gpu)
