"""Redraw the deblais 1.2.1 benchmark figures from the published CSV files."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

colors = {"uniform": "#4285d4", "integer": "#bc67a2", "random": "#269d78"}
labels = {"uniform": "Assignment", "integer": "Integer masses", "random": "Real masses"}


def axes_style(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(which="major", alpha=0.21)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Points per cloud")
    ax.set_ylabel("Wall time (s)")


def render_clouds(raw, out):
    finished = raw[(raw.kind == "cloud") & (raw.status == "ok")]
    groups = finished.groupby(["dimension", "masses", "n"])
    cloud = groups.seconds.median()
    for key, seeds in groups.seed:
        n = key[2]
        expected = 3 if n <= 300_000 else 2 if n <= 3_000_000 else 1
        if set(seeds) != set(range(1, expected + 1)):
            cloud = cloud.drop(key)
    compare = raw[(raw.kind != "cloud") & (raw.status == "ok")].copy()
    for theme in ["light", "dark"]:
        with plt.style.context("dark_background" if theme == "dark" else "default"):
            bg = "#1e2129" if theme == "dark" else "white"
            fig, axs = plt.subplots(
                2, 2, figsize=(10, 6.6), layout="constrained", facecolor=bg
            )
            for dim, ax in enumerate(axs.flat, 1):
                ax.set_facecolor(bg)
                axes_style(ax)
                ax.set_title(
                    f"{dim} dimension" + ("s" if dim > 1 else ""),
                    loc="left",
                    fontweight="bold",
                    fontsize=12,
                )
                for mode in labels:
                    if (dim, mode) not in cloud.index.droplevel("n"):
                        continue
                    a = cloud.loc[dim, mode].sort_index()
                    ax.plot(
                        a.index,
                        a.values,
                        "o-",
                        color=colors[mode],
                        ms=3,
                        label=labels[mode],
                    )
                ax.set_xlim(700, 1.4e8)
                if not ax.lines:
                    ax.set_ylim(0.001, 1)
                    ax.text(
                        0.5,
                        0.5,
                        "Awaiting a complete seed set",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
                elif dim == 1:
                    ax.legend(frameon=False, fontsize=8)
            fig.savefig(out / f"size-grid-{theme}.png", dpi=180, facecolor=bg)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained", facecolor=bg)
            ax.set_facecolor(bg)
            axes_style(ax)
            for kind, label, color in [
                ("same", "deblais", "#4285d4"),
                ("reference", "network_simplex", "#da8152"),
            ]:
                for t, linestyle, marker in [(1, "-", "o"), (16, "--", "s")]:
                    d = compare[
                        (compare.kind == kind) & (compare.threads == t)
                    ].sort_values("n")
                    if len(d):
                        ax.plot(
                            d.n,
                            d.seconds,
                            linestyle="none" if kind == "reference" else linestyle,
                            marker=marker,
                            ms=4,
                            color=color,
                            label=f"{label}, {t} thread" + ("s" if t != 1 else ""),
                        )
            if ax.lines:
                ax.legend(frameon=False)
            else:
                ax.set_ylim(0.001, 1)
                ax.text(
                    0.5,
                    0.5,
                    "Awaiting matched-instance timings",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9,
                )
            ax.set_xlim(700, 1.4e8)
            fig.savefig(out / f"comparison-{theme}.png", dpi=180, facecolor=bg)
            plt.close(fig)


palette = [
    "#368bd6",
    "#cc7c3d",
    "#ab66af",
    "#259a83",
    "#a58a2a",
    "#bb5e69",
    "#53aebe",
    "#898aaa",
]
sizes = [32, 64, 128, 256, 512]


def render_dotmark(data, out):
    data = data.sort_values(
        ["device", "solver", "class", "n", "first", "second", "threads"]
    )
    ours = data[(data.method == "deblais") & data.usable]
    good = data[
        data.usable
        & data["first"].eq(1001)
        & data.second.eq(1002)
        & data["class"].eq("WhiteNoise")
    ].copy()
    # Show each CPU timing with its actual affinity. Missing/failed samples break the line.
    good["series"] = [
        f"{r.solver} · {int(r.threads)}T"
        if r.device == "cpu"
        else f"{r.solver} · RTX 5090"
        for r in good.itertuples()
    ]
    labels = sorted(good.series.unique())
    colors = {s: plt.get_cmap("tab20")(i % 20) for i, s in enumerate(labels)}
    for theme in ["light", "dark"]:
        dark = theme == "dark"
        bg = "#1e2129" if dark else "white"
        with plt.style.context("dark_background" if dark else "default"):

            def make(*args, **kw):
                f, a = plt.subplots(*args, layout="constrained", facecolor=bg, **kw)
                for ax in np.ravel(a):
                    ax.set_facecolor(bg)
                    ax.grid(axis="y", alpha=0.2, which="major")
                    ax.spines[["top", "right"]].set_visible(False)
                return f, a

            def save(f, key):
                for axis in f.axes:
                    missing = False
                    if axis.get_yscale() == "log" and not np.isfinite(
                        axis.dataLim.minposy
                    ):
                        axis.set_ylim(0.001, 1)
                        missing = True
                    if axis.get_xscale() == "log" and not np.isfinite(
                        axis.dataLim.minposx
                    ):
                        axis.set_xlim(
                            (0.001, 1) if key != "dotmark-solvers" else (28, 590)
                        )
                        missing = True
                    if missing:
                        axis.text(
                            0.5,
                            0.5,
                            "No completed measurements",
                            transform=axis.transAxes,
                            ha="center",
                            va="center",
                            fontsize=8,
                        )
                if key in ("dotmark-classes", "dotmark-deblais"):
                    total = data[data.method == "deblais"].scheduled.sum()
                    f.suptitle(
                        f"deblais 1.2.1 on Workstation · {len(ours):,} of {total:,} validated CPU runs",
                        fontsize=11,
                    )
                else:
                    f.suptitle("Workstation · WhiteNoise images 1001 and 1002", fontsize=11)
                f.savefig(out / f"{key}-{theme}.png", dpi=180, facecolor=bg)
                plt.close(f)

            fig, ax = make(figsize=(8, 4.7))
            rng = np.random.default_rng(42)
            for idx, t in enumerate((1, 8)):
                pts = ours[ours.threads == t]
                for si, n in enumerate(sizes):
                    samples = pts[pts.n == n].wall_seconds
                    pos = si + (idx - 0.5) * 0.25
                    ax.scatter(
                        pos + rng.uniform(-0.075, 0.075, len(samples)),
                        samples,
                        s=3,
                        color=palette[idx],
                        alpha=0.3,
                    )
                    if len(samples):
                        med = samples.median()
                        ax.hlines(
                            med,
                            pos - 0.093,
                            pos + 0.093,
                            colors="white" if dark else "#16181b",
                            lw=2,
                            zorder=3,
                        )
                ax.scatter(
                    [],
                    [],
                    color=palette[idx],
                    s=20,
                    label=f"{t} thread" + ("s" if t > 1 else ""),
                )
            ax.legend(frameon=False)
            ax.set(
                yscale="log",
                xticks=range(5),
                xticklabels=[f"{n} × {n}" for n in sizes],
                xlabel="Image resolution",
                ylabel="Wall time per solve (s)",
            )
            save(fig, "dotmark-deblais")
            classes = sorted(ours["class"].unique())
            fig, axs = make(1, 5, figsize=(12, 5.6), sharey=True)
            for ax, n in zip(axs, sizes):
                for ci, cl in enumerate(classes):
                    for ti, t in enumerate((1, 8)):
                        d = ours[
                            (ours["class"] == cl) & (ours.threads == t) & (ours.n == n)
                        ].wall_seconds
                        if d.empty:
                            continue
                        bp = ax.boxplot(
                            d,
                            vert=False,
                            positions=[ci + (ti - 0.5) * 0.30],
                            widths=0.25,
                            patch_artist=True,
                            showfliers=True,
                            manage_ticks=False,
                        )
                        bp["boxes"][0].set_facecolor(palette[ti])
                        bp["medians"][0].set_color("white" if dark else "black")
                ax.set(title=f"{n} × {n}", xscale="log", xlabel="Seconds")
            axs[0].set_yticks(range(len(classes)), classes)
            axs[0].invert_yaxis()
            save(fig, "dotmark-classes")
            fig, ax = make(figsize=(11, 6))
            for solver, d in good.groupby("series", sort=True):
                values = d.set_index("n").wall_seconds.reindex(sizes)
                ax.plot(sizes, values, "o-", ms=4, color=colors[solver], label=solver)
            ax.set(
                xscale="log",
                yscale="log",
                xticks=sizes,
                xticklabels=sizes,
                xlabel="Pixels per side",
                ylabel="Wall time (s)",
            )
            if labels:
                ax.legend(frameon=False, fontsize=8, ncol=2)
            save(fig, "dotmark-solvers")
            fig, axs = make(1, 2, figsize=(10, 4.8))
            for ax, n in zip(axs, (128, 512)):
                for solver, d in good.groupby("series", sort=True):
                    d = d[d.n == n]
                    if d.empty:
                        continue
                    if d.relative_cost_error.notna().any():
                        plan_label = (
                            solver + " · recovered plan"
                            if d.method.iloc[0] == "hot"
                            else solver
                        )
                        ax.scatter(
                            d.relative_cost_error.clip(lower=1e-15),
                            d.wall_seconds,
                            s=40,
                            color=colors[solver],
                            label=plan_label,
                        )
                    if (
                        d.method.iloc[0] == "hot"
                        and d.relative_reported_cost_error.notna().any()
                    ):
                        ax.scatter(
                            d.relative_reported_cost_error.clip(lower=1e-15),
                            d.solve_seconds,
                            s=55,
                            marker="x",
                            color=colors[solver],
                            label="HOT · reported, solve only",
                        )
                ax.set(
                    xscale="log",
                    yscale="log",
                    title=f"{n} × {n}",
                    xlabel="Relative cost error (floor 10⁻¹⁵)",
                    ylabel="Wall time (s)",
                )
            handles = {}
            for ax in axs:
                for h, l in zip(*ax.get_legend_handles_labels()):
                    handles[l] = h
            if handles:
                fig.legend(
                    handles.values(),
                    handles,
                    loc="outside lower center",
                    ncols=3,
                    fontsize=8,
                    frameon=False,
                )
            save(fig, "dotmark-tradeoff")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("docs/data"),
        help="directory with the 1.2.1 CSVs",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("docs/perf"), help="destination for PNGs"
    )
    parser.add_argument("--series", choices=("all", "clouds", "dotmark"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.series in ("all", "clouds"):
        data = pd.read_csv(
            args.data / "point-clouds-1.2.1.csv", float_precision="round_trip"
        )
        render_clouds(data, args.output)
    if args.series in ("all", "dotmark"):
        parts = [
            pd.read_csv(
                args.data / f"dotmark-{device}-1.2.1.csv", float_precision="round_trip"
            )
            for device in ("cpu", "gpu")
        ]
        render_dotmark(pd.concat(parts, ignore_index=True), args.output)


if __name__ == "__main__":
    main()
