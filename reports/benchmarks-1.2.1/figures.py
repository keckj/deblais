"""Redraw the deblais 1.2 benchmark figures from the published CSV files.

The point-cloud series measured deblais 1.2.1, the DOTmark series deblais 1.2.2.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator

# Palette of the original README and DOTmark figures.
THEMES = {
    "light": dict(
        text="#191919",
        axis="#666666",
        grid="#e2e2e2",
        guide="#9a9a9a",
        blue="#257de0",
        orange="#f47230",
        green="#00b894",
        purple="#934cbb",
        pink="#d6457a",
    ),
    "dark": dict(
        text="#efefef",
        axis="#9c9c9c",
        grid="#3a3a3a",
        guide="#7a7a7a",
        blue="#338ced",
        orange="#e76624",
        green="#00a888",
        purple="#cd96ef",
        pink="#e05a8a",
    ),
}
SIDES = np.array([32, 64, 128, 256, 512])
FAMILIES = [
    ("uniform", "assignment (uniform masses)", "blue"),
    ("random", "random real masses", "green"),
    ("integer", "integer (auto)", "purple"),
]


def axes_style(ax, theme, grid_axis="both"):
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(theme["axis"])
    ax.tick_params(colors=theme["axis"], labelsize=8)
    ax.tick_params(which="minor", length=2, colors=theme["grid"])
    ax.grid(which="major", axis=grid_axis, color=theme["grid"], lw=0.8)
    ax.grid(which="minor", axis=grid_axis, color=theme["grid"], lw=0.4, alpha=0.6)
    ax.xaxis.label.set_color(theme["text"])
    ax.yaxis.label.set_color(theme["text"])
    ax.title.set_color(theme["text"])


def log_axes(ax, theme):
    ax.set(xscale="log", yscale="log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(LogLocator(subs=np.arange(2, 10), numticks=100))
        axis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(numticks=30))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    axes_style(ax, theme)


def pixel_axes(ax, theme):
    log_axes(ax, theme)
    ax.set_xticks(SIDES**2, [f"{n}²" for n in SIDES])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("pixels per image")


def slope_guides(ax, theme, x0, y0, powers):
    xmax = ax.get_xlim()[1]
    ymax = ax.get_ylim()[1]
    for k in powers:
        end = min(xmax, x0 * (ymax / y0) ** (1 / k))
        yend = y0 * (end / x0) ** k
        ax.plot(
            [x0, end],
            [y0, yend],
            "--",
            color=theme["guide"],
            lw=1,
            scalex=False,
            scaley=False,
            zorder=0,
        )
        right = end == xmax
        ax.annotate(
            "$n$" if k == 1 else f"$n^{k}$",
            (end, yend),
            xytext=(-2 if right else 4, -3),
            textcoords="offset points",
            va="top",
            ha="right" if right else "left",
            fontsize=9,
            color=theme["guide"],
        )


def exponent(x, y, minimum):
    keep = x >= minimum
    if np.count_nonzero(keep) < 3:
        return None
    return np.polyfit(np.log(x[keep]), np.log(y[keep]), 1)[0]


def save(fig, out, name, mode, dpi=180):
    fig.savefig(out / f"{name}-{mode}.png", dpi=dpi, transparent=True)
    plt.close(fig)


def render_clouds(raw, reference, out):
    finished = raw[(raw.kind == "cloud") & (raw.status == "ok")]
    medians = {}
    for (dim, mass, n), group in finished.groupby(["dimension", "masses", "n"]):
        expected = 3 if n <= 300_000 else 2 if n <= 3_000_000 else 1
        if sorted(group.seed) == list(range(1, expected + 1)):
            medians.setdefault((dim, mass), {})[n] = group.seconds.median()

    same = raw[(raw.kind == "same") & (raw.status == "ok")]
    for mode, theme in THEMES.items():
        fig, axs = plt.subplots(2, 2, figsize=(7.6, 6.2), sharey=True, layout="constrained")
        origins = []
        for dim, ax in enumerate(axs.flat, 1):
            log_axes(ax, theme)
            ax.set_title(f"dimension {dim}", fontsize=10)
            ax.set_xlim(600, 1.65e8)
            fits = []
            starts = []
            for family, label, color in FAMILIES:
                values = medians.get((dim, family))
                if not values:
                    continue
                points = pd.Series(values).sort_index()
                x, y = points.index.to_numpy(), points.to_numpy()
                ax.plot(x, y, "-o", lw=2, ms=4, mec="none", color=theme[color], label=label)
                starts.append((x[0], y[0]))
                alpha = exponent(x, y, 100_000)
                if alpha is not None:
                    fits.append(
                        Line2D([], [], lw=2, color=theme[color], label=rf"$\alpha$ = {alpha:.2f}")
                    )
            origins.append(min(starts) if starts else None)
            ax.legend(
                handles=fits,
                loc="lower right",
                frameon=False,
                handlelength=1.6,
                fontsize=8,
                labelcolor=theme["text"],
            )
        for ax, start in zip(axs.flat, origins):
            if start:
                slope_guides(ax, theme, start[0], start[1] * 0.5, (1, 2))
        for ax in axs[1]:
            ax.set_xlabel("points per cloud $n$", fontsize=9)
        for ax in axs[:, 0]:
            ax.set_ylabel("time (s), 192 threads", fontsize=9)
        handles = [
            Line2D([], [], color=theme[c], lw=2, marker="o", ms=4, label=label)
            for _, label, c in FAMILIES
        ]
        fig.legend(
            handles=handles,
            loc="outside upper center",
            ncols=3,
            frameon=False,
            fontsize=8.5,
            labelcolor=theme["text"],
        )
        save(fig, out, "size-grid", mode, dpi=160)

        fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
        log_axes(ax, theme)
        for samples, threads, label, color, line, marker, fit_start in [
            (reference, 1, "network_simplex, 1 thread", "axis", "-", "o", 10_000),
            (reference, 16, "network_simplex, 16 threads", "axis", "--", "^", 10_000),
            (same, 1, "deblais 1.2.1, 1 thread", "blue", "-", "o", 100_000),
            (same, 16, "deblais 1.2.1, 16 threads", "orange", "-", "^", 100_000),
        ]:
            d = samples[samples.threads == threads].sort_values("n")
            if d.empty:
                continue
            alpha = exponent(d.n.to_numpy(), d.seconds.to_numpy(), fit_start)
            if alpha is not None:
                label += rf"   $\alpha$ = {alpha:.2f}"
            ax.plot(
                d.n,
                d.seconds,
                linestyle=line,
                marker=marker,
                lw=2,
                ms=4.5,
                color=theme[color],
                label=label,
            )
        ax.set(xlim=(650, 1.6e8), xlabel="points per cloud $n$", ylabel="time (s)")
        ax.set_title("random masses, dimension 2 (test case of network_simplex)", fontsize=10)
        if not (reference.empty and same.empty):
            slope_guides(ax, theme, 1000, 0.01, (1, 2, 3))
            ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=theme["text"])
        save(fig, out, "comparison", mode)


def dotmark_times(ours, theme):
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    pixel_axes(ax, theme)
    rng = np.random.default_rng(0)
    for t, factor, color, marker in [(1, 0.80, "blue", "o"), (16, 1.25, "orange", "s")]:
        medians = []
        centers = SIDES**2 * factor
        for n, x in zip(SIDES, centers):
            times = ours[(ours.n == n) & (ours.threads == t)].wall_seconds
            medians.append(times.median())
            if times.empty:
                continue
            if len(times) > 1:
                ax.scatter(
                    x * np.exp(rng.uniform(-0.11, 0.11, len(times))),
                    times,
                    marker=marker,
                    s=12,
                    lw=0,
                    alpha=0.55,
                    color=theme[color],
                    zorder=2,
                )
        # With one observation the marker is the measurement itself.
        ax.plot(
            centers,
            medians,
            marker=marker,
            ms=6.5,
            mec=theme["text"],
            mew=0.6,
            color=theme[color],
            lw=1.2,
            zorder=3,
            label=f"{t} thread" + ("s" if t > 1 else ""),
        )
    ax.set_xlim(32**2 * 0.55, 512**2 * 1.8)
    ax.set_ylim(min(0.004, ours.wall_seconds.min() * 0.8), max(100, ours.wall_seconds.max() * 1.25))
    x = np.array([128**2, 512**2 * 1.3])
    y = 0.06 * x / x[0]
    ax.plot(x, y, "--", color=theme["guide"], lw=1)
    ax.annotate(
        "linear",
        (x[-1], y[-1]),
        xytext=(-2, -3),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=8,
        color=theme["guide"],
    )
    ax.set_ylabel("wall time (s)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=theme["text"])
    return fig


def dotmark_classes(ours, classes, theme):
    fig, axs = plt.subplots(1, len(SIDES), figsize=(10.5, 5.2), sharey=True, layout="constrained")
    ys = np.arange(len(classes))[::-1]
    for ax, n in zip(axs, SIDES):
        ax.set_xscale("log")
        axes_style(ax, theme, grid_axis="x")
        for y in ys[1::2]:
            ax.axhspan(y - 0.5, y + 0.5, color=theme["grid"], alpha=0.35, lw=0, zorder=0)
        samples = ours[ours.n == n]
        for (cl, t), group in samples.groupby(["class", "threads"]):
            color = theme["blue" if t == 1 else "orange"]
            pos = ys[classes.index(cl)] + (0.18 if t == 1 else -0.18)
            if len(group) == 1:
                ax.plot(group.wall_seconds.iloc[0], pos, marker="o", ms=4, color=color)
            else:
                ax.boxplot(
                    group.wall_seconds,
                    positions=[pos],
                    vert=False,
                    widths=0.3,
                    patch_artist=True,
                    manage_ticks=False,
                    boxprops=dict(facecolor=color, edgecolor=color, alpha=0.45, lw=0.8),
                    medianprops=dict(color=theme["text"], lw=1.4),
                    whiskerprops=dict(color=color),
                    capprops=dict(color=color),
                    flierprops=dict(marker="o", ms=2.2, mfc=color, mec="none", alpha=0.7),
                )
        if not samples.empty:
            lo, hi = samples.wall_seconds.min(), samples.wall_seconds.max()
            ax.set_xlim(lo / 1.5, hi * 1.5)
            ticks = matplotlib.ticker.MaxNLocator(3, steps=[1, 2, 5, 10]).tick_values(
                lo / 1.5, hi * 1.5
            )
            ax.xaxis.set_major_locator(
                FixedLocator([t for t in ticks if lo / 1.5 <= t <= hi * 1.5])
            )
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{n} × {n}", fontsize=10)
        ax.set_xlabel("wall time (s)", fontsize=8.5)
    axs[0].set(yticks=ys, yticklabels=classes, ylim=(-0.6, len(classes) - 0.4))
    handles = [
        Patch(facecolor=theme[c], alpha=0.6, label=lab)
        for c, lab in [("blue", "1 thread"), ("orange", "16 threads")]
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncols=2,
        frameon=False,
        fontsize=8.5,
        labelcolor=theme["text"],
    )
    return fig


def time_to_solution(times):
    """Median wall time when the cases that did not return count as infinitely slow."""
    values = np.where(pd.notna(times), times, np.inf)
    if not len(values):
        return np.nan
    median = np.median(values)
    return median if np.isfinite(median) else np.nan


SOLVER_NAMES = {
    "deblais": "deblais",
    "gridot": "GridOT",
    "network_simplex": "network_simplex",
    "matryoshka": "MatryoshkaIIO",
    "bspot": "BSP-OT",
    "shielding": "R shielding",
}
SOLVER_STYLES = {
    "deblais": ("blue", "o"),
    "gridot": ("orange", "s"),
    "network_simplex": ("purple", "D"),
    "matryoshka": ("green", "^"),
    "bspot": ("pink", "v"),
    "shielding": ("axis", "P"),
}
SOLVER_PANELS = [
    ("exact solvers", ["deblais", "gridot", "network_simplex", "matryoshka"]),
    ("approximate solvers (deblais shown for reference)", ["deblais", "bspot", "shielding"]),
]


def dotmark_solvers(chosen, theme):
    """Median over the ten classes of images 1001-1002; a case without a result is slower than any."""
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True, layout="constrained")
    for ax, (title, methods) in zip(axs, SOLVER_PANELS):
        pixel_axes(ax, theme)
        ax.set_title(title, fontsize=10)
        endpoints = {}
        for method in methods:
            for t in (1, 16):
                rows = chosen[chosen.method.eq(method) & chosen.threads.eq(t)]
                times = pd.Series(
                    [
                        time_to_solution(g.wall_seconds.where(g.usable))
                        for _, g in rows.groupby("n")
                    ],
                    index=sorted(rows.n.unique()),
                ).reindex(SIDES)
                if times.isna().all():
                    continue
                color, marker = SOLVER_STYLES[method]
                ax.plot(
                    SIDES**2,
                    times,
                    "--" if t == 1 else "-",
                    color=theme[color],
                    lw=2,
                    marker=marker,
                    ms=4,
                    mec="none",
                )
                n = times.last_valid_index()
                endpoints.setdefault(n, []).append((times[n], f"{SOLVER_NAMES[method]}, {t}T"))
        for n, items in endpoints.items():
            previous = -np.inf
            for seconds, label in sorted(items):
                label_y = max(seconds, previous * 1.65)
                ax.annotate(
                    label,
                    (n**2, label_y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.5,
                    color=theme["text"],
                )
                previous = label_y
        ax.set_xlim(32**2 * 0.7, 512**2 * 14)
    returned = chosen.wall_seconds.where(chosen.usable)
    axs[0].set_ylim(min(0.001, returned.min() * 0.7), max(1000, returned.max() * 2))
    axs[0].set_ylabel("median wall time over the 10 classes (s)")
    return fig


def dotmark_tradeoff(cpu, theme, sides=(32, 256)):
    """Median wall time against median relative cost error, per solver and thread count."""
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True, layout="constrained")
    floor = 1e-15
    for ax, n in zip(axs, sides):
        subset = cpu[cpu.n.eq(n)]
        if n > 32:
            subset = subset[subset["first"].eq(1001) & subset.second.eq(1002)]
        ax.set(
            xscale="log",
            yscale="log",
            title=f"{n} × {n} pixels, "
            + ("all 450 pairs" if n == 32 else "images 1001-1002 of the 10 classes"),
            xlabel="median relative error on the cost",
            xlim=(floor / 30, 30),
        )
        axes_style(ax, theme)
        ax.title.set_fontsize(10)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.set_xticks(
            [floor, 1e-12, 1e-9, 1e-6, 1e-3, 1], ["≤ 1e-15", "1e-12", "1e-9", "1e-6", "1e-3", "1"]
        )
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axvspan(floor / 6, floor * 6, color=theme["grid"], alpha=0.5, lw=0, zorder=0)
        for (method, t), g in subset.groupby(["method", "threads"]):
            seconds = time_to_solution(g.wall_seconds.where(g.usable))
            error = g.loc[g.usable, "relative_cost_error"].median()
            if pd.isna(seconds) or pd.isna(error):
                continue
            x = max(error, floor)
            ours = method == "deblais"
            color, marker = SOLVER_STYLES[method]
            ax.scatter(x, seconds, marker=marker, s=48 if ours else 30, zorder=3, color=theme[color])
            left = error >= 1e-3
            ax.annotate(
                f"{SOLVER_NAMES[method]}, {int(t)}T",
                (x, seconds),
                xytext=(-6 if left else 6, 4 if t == 1 else -4),
                textcoords="offset points",
                va="center",
                ha="right" if left else "left",
                fontsize=7.5,
                color=theme["text"],
                weight="bold" if ours else "normal",
            )
    returned = cpu.wall_seconds.where(cpu.usable)
    axs[0].set_ylim(min(0.001, returned.min() * 0.7), max(1000, returned.max() * 2))
    axs[0].set_ylabel("median wall time (s)")
    return fig


def render_dotmark(data, out):
    data = data.sort_values(["device", "solver", "class", "n", "first", "second", "threads"])
    classes = sorted(data.loc[data.method == "deblais", "class"].unique())
    ours = data[data.usable & data.method.eq("deblais")]
    cpu = data[data.device.eq("cpu")]
    chosen = cpu[cpu["first"].eq(1001) & cpu.second.eq(1002)]
    for mode, theme in THEMES.items():
        save(dotmark_times(ours, theme), out, "dotmark-deblais", mode)
        save(dotmark_classes(ours, classes, theme), out, "dotmark-classes", mode)
        save(dotmark_solvers(chosen, theme), out, "dotmark-solvers", mode)
        save(dotmark_tradeoff(cpu, theme), out, "dotmark-tradeoff", mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("docs/data"),
        help="directory with the published CSVs",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("docs/perf"), help="destination for PNGs"
    )
    parser.add_argument("--series", choices=("all", "clouds", "dotmark"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.series in ("all", "clouds"):
        data = pd.read_csv(args.data / "point-clouds-1.2.1.csv", float_precision="round_trip")
        reference = pd.read_csv(args.data / "network-simplex-reference-2026-11-28.csv")
        render_clouds(data, reference, args.output)
    if args.series in ("all", "dotmark"):
        parts = [
            pd.read_csv(args.data / f"dotmark-{device}-1.2.2.csv", float_precision="round_trip")
            for device in ("cpu", "gpu")
        ]
        render_dotmark(pd.concat(parts, ignore_index=True), args.output)


if __name__ == "__main__":
    main()
