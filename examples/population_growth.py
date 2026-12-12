"""Growth of a population of cells between two snapshots: a Kullback-Leibler penalty.

Two snapshots of a population are taken some hours apart, in a plane where each cell is a point
(two coordinates of its state). Between them the cells drift, divide and die, and the snapshots
do not hold the same cells: nobody knows which cell of the second descends from which cell of
the first, nor how many descendants each cell left.

Unbalanced transport answers both at once, in expectation. Every cell of the second snapshot is
one unit of mass, fixed, that the plan may share among several likely ancestors. The mass that a cell of the first snapshot sends is
free: it is its expected number of descendants, and leaving one unit costs a Kullback-Leibler penalty,

    min  sum_ij P_ij |x_i - y_j|^2  +  penalty * sum_i KL(r_i | 1),      P^T 1 = 1,   r = P 1.

The penalty is the one of a growth: at the optimum r_i = exp(-f_i / penalty), a rate that
multiplies the mass of the cell and never cancels it, where f is the potential of the sources.
The penalty is the price of growth: it tells how much of the change of density is read as
growth, and how much as displacement.

This is the model of Schiebinger et al. (Cell, 2019), solved there with an entropic blur. Here
the plan is exact: a forest, with its dual certificate.

    python examples/population_growth.py
    python examples/population_growth.py --cells 50000 --penalty 0.3
"""

import argparse
import time

import numpy as np

import deblais


def snapshots(cells, seed=0):
    """Cells of the first snapshot, their mean number of descendants, and the second snapshot."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(cells, 2)) * [0.8, 0.5]
    rate = 0.3 + 2.7 / (1 + np.exp(-4 * x[:, 0]))  # the left side dies, the right side divides
    parent = np.repeat(np.arange(cells), rng.poisson(rate))
    y = x[parent] + [0.0, 0.15] + 0.08 * rng.normal(size=(len(parent), 2))
    return x, rate, y


def growth(x, y, penalty, threads):
    """Descendants of each cell of x, and the plan they are read on."""
    # One unit per cell. The sources pay the penalty; the targets are fixed, by an infinite one.
    plan = deblais.unbalanced.solve(
        x,
        y,
        np.ones(len(x)),
        np.ones(len(y)),
        deblais.KL(penalty),
        deblais.Fixed(),
        options=deblais.Options(threads=threads),
    )
    return np.exp(-plan.f / penalty), plan


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cells", type=int, default=100000, help="cells of the first snapshot")
    parser.add_argument(
        "--penalty", type=float, default=0.1, help="price of growth, in the unit of the squared distances"
    )
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="population-growth.png")
    args = parser.parse_args()

    x, rate, y = snapshots(args.cells)
    sweep = sorted({3.0, 1.0, args.penalty}, reverse=True)
    found = {}
    for c in sweep:
        began = time.perf_counter()
        found[c], plan = growth(x, y, c, args.threads)
        seconds = time.perf_counter() - began
        error = np.abs(np.log2(found[c] / rate)).mean()
        print(
            f"penalty {c:g}: {len(x)} cells to {len(y)}, {seconds:.1f} s, {plan.status}, {len(plan.mass)} routes, "
            f"mean error of the rate x{2 ** error:.2f}"
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1.12, 0.8]})
    rng = np.random.default_rng(1)
    some_x, some_y = (rng.permutation(len(v))[:40000] for v in (x, y))
    both = np.concatenate([x[some_x], y[some_y]])
    tint = np.array(["#2c3e50"] * len(some_x) + ["#e67e22"] * len(some_y))
    mixed = rng.permutation(len(both))  # neither snapshot hides the other
    ax.scatter(*both[mixed].T, s=0.6, color=tint[mixed], linewidths=0, rasterized=True)
    for color, label in (
        ("#2c3e50", f"first snapshot, {len(x):,} cells"),
        ("#e67e22", f"second snapshot, {len(y):,} cells"),
    ):
        ax.plot([], [], "o", color=color, markersize=5, label=label)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=9)
    ax.set_title("Two snapshots, 40,000 cells of each shown")

    best = found[args.penalty]
    order = rng.permutation(len(x))[:150000]
    image = bx.scatter(
        *x[order].T, c=np.log2(best[order]), s=0.8, cmap="RdBu_r", vmin=-2, vmax=2, linewidths=0, rasterized=True
    )
    bar = fig.colorbar(image, ax=bx, fraction=0.046, pad=0.02, ticks=[-2, -1, 0, 1, 2])
    bar.ax.set_yticklabels(["\u2264 1/4", "1/2", "1", "2", "\u2265 4"])
    bar.set_label("descendants of a cell")
    bx.set_title(f"Growth read on the plan, penalty {args.penalty:g}")
    for a in (ax, bx):
        a.set_aspect("equal")
        a.set_xlim(-2.6, 2.6)
        a.set_ylim(-1.9, 2.2)
        a.set_xticks([])
        a.set_yticks([])

    # Median of the growth found among the cells of nearly the same true rate.
    edges = np.quantile(rate, np.linspace(0, 1, 25))
    middle = [np.median(rate[(rate >= lo) & (rate <= hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
    shades = dict(zip(sweep, ["#9ecae1", "#4292c6", "#08519c"]))
    for c in sweep:
        inside = [(rate >= lo) & (rate <= hi) for lo, hi in zip(edges[:-1], edges[1:])]
        cx.plot(middle, [np.median(found[c][k]) for k in inside], color=shades[c], linewidth=2)
        cx.annotate(
            f"penalty {c:g}",
            (middle[-1], np.median(found[c][inside[-1]])),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color="0.2",
        )
    cx.plot([0.3, 3], [0.3, 3], color="0.5", linewidth=1, linestyle="--")
    cx.annotate("true rate", (0.42, 0.42), xytext=(6, -10), textcoords="offset points", fontsize=9, color="0.35")
    cx.set_xscale("log")
    cx.set_yscale("log")
    cx.set_xticks([0.3, 0.5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"])
    cx.set_yticks([0.3, 0.5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"])
    cx.minorticks_off()
    cx.set_xlim(0.27, 6.5)
    cx.set_xlabel("true mean number of descendants")
    cx.set_ylabel("descendants read on the plan (median)")
    cx.set_title("The penalty sets what counts as growth")
    cx.grid(color="0.9", linewidth=0.6)
    for side in ("top", "right"):
        cx.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print("written:", args.out)


if __name__ == "__main__":
    main()
