# SPDX-License-Identifier: MIT OR Apache-2.0
"""Growth with a ceiling: cells that divide once at most, and the penalty that knows it.

Two snapshots of a population are taken less than one cell cycle apart: between them a cell
dies, lives, or divides once. It leaves zero, one or two descendants, never three. Unbalanced
transport reads the number of descendants of each cell as the mass that it sends (Schiebinger
et al., Cell, 2019), at the price of a penalty on that number,

    min  sum_ij P_ij |x_i - y_j|^2  +  penalty * sum_i D(r_i | 1),      P^T 1 = 1,   r = P 1.

The penalty is where the model of the growth goes. Each one below is the rate function of
Cramer of a law of the descendants of mean one: the cost, per cell, of seeing a large group
of independent cells average r descendants where one was expected. Here it is used as a
convex penalty on the mean read on each cell (Baradat and Lavenant, 2021, tie unbalanced
transport to a branching Brownian motion):

- a law of Poisson of mean one gives the Kullback-Leibler divergence, r log r - r + 1: any number of
  descendants has a price;
- two chances of one half, a binomial law B(2, 1/2), give r log r + (2 - r) log(2 - r), the entropy of a mixture, or of
  Fermi-Dirac: its slope is infinite at 2, a ceiling that no price lifts;
- a geometric law on 0, 1, 2, ... of parameter 1/2 gives r log r - (1 + r) log((1 + r) / 2),
  with a lighter price on the large families.

A cell at x leaves B(2, m(x) / 2) descendants, of mean m(x) = 0.2 + 1.7 / (1 + exp(-4 x_1)).
The three penalties are measured here on the same snapshots, against the true rates m. What helps is the
ceiling: the penalty of the two chances reads no cell above two descendants, where the two
others read more than two on nearly one cell in ten.

    python examples/growth_ceiling.py
    python examples/growth_ceiling.py --cells 100000 --penalty 0.05

Needs NumPy, symox and Matplotlib, and a C++17 compiler for the penalties.
"""

import argparse
import time

import numpy as np

import deblais


def penalties():
    """Each law of the descendants: its rate function, as an expression and in numbers, and its color."""
    import symox as sp

    r, a = deblais.penalty_symbols()
    s = r / a
    with np.errstate(all="ignore"):
        return [
            (
                "two chances of one half",
                a * (s * sp.log(s) + (2 - s) * sp.log(2 - s)),
                lambda s: np.where(s <= 2, s * np.log(s) + (2 - s) * np.log(np.maximum(2 - s, 1e-300)), np.nan),
                "#257de0",
            ),
            ("Poisson", a * (s * sp.log(s) - s + 1), lambda s: s * np.log(s) - s + 1, "#f47230"),
            (
                "geometric",
                a * (s * sp.log(s) - (1 + s) * sp.log((1 + s) / 2)),
                lambda s: s * np.log(s) - (1 + s) * np.log((1 + s) / 2),
                "#00b894",
            ),
        ]


def snapshots(cells, seed=0):
    """Cells of the first snapshot, their mean number of descendants, and the second snapshot."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(cells, 2)) * [0.8, 0.5]
    rate = 0.2 + 1.7 / (1 + np.exp(-4 * x[:, 0]))  # the left side dies, the right side divides
    parent = np.repeat(np.arange(cells), rng.binomial(2, rate / 2))  # death, life or one division
    y = x[parent] + [0.0, 0.15] + 0.08 * rng.normal(size=(len(parent), 2))
    return x, rate, y


def growth(x, y, penalty, divergence, threads):
    """Descendants of each cell of x, and the plan they are read on."""
    # One unit per cell. The sources pay the penalty; the targets are fixed, by an infinite one.
    plan = deblais.unbalanced.solve(
        x,
        y,
        np.ones(len(x)),
        np.ones(len(y)),
        deblais.Divergence(divergence, penalty),
        deblais.Fixed(),
        options=deblais.Options(threads=threads),
    )
    return np.bincount(plan.source, plan.mass, minlength=len(x)), plan


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cells", type=int, default=60000, help="cells of the first snapshot")
    parser.add_argument(
        "--penalty", type=float, default=0.1, help="price of growth, in the unit of the squared distances"
    )
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="growth-ceiling.png")
    args = parser.parse_args()

    x, rate, y = snapshots(args.cells)
    found = {}
    for name, divergence, _, _ in penalties():
        began = time.perf_counter()
        found[name], plan = growth(x, y, args.penalty, divergence, args.threads)
        seconds = time.perf_counter() - began
        error = np.sqrt(np.mean((found[name] - rate) ** 2))
        print(
            f"{name:24s} {len(x)} cells to {len(y)}, {seconds:5.1f} s, {plan.status}, error of the rate {error:.3f} (rms), "
            f"cells read above two descendants: {np.mean(found[name] > 2):.1%}, most: {found[name].max():.2f}"
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [0.8, 1.12, 0.9]})

    # The penalties: what it costs to read s descendants where one was expected.
    s = np.linspace(1e-9, 3.4, 1500)
    places = {
        "two chances of one half": (1.93, 1.2, "right"),
        "Poisson": (3.05, 1.42, "right"),
        "geometric": (3.3, 0.7, "right"),
    }
    for name, _, value, color in penalties():
        with np.errstate(all="ignore"):
            ax.plot(s, value(s), color=color, linewidth=2)
        at, height, side = places[name]
        ax.annotate(
            name,
            (at, height),
            ha=side,
            va="bottom",
            fontsize=9.5,
            color="0.15",
            xytext=(-5, 2),
            textcoords="offset points",
        )
    ax.axvline(2, color="0.5", linewidth=1, linestyle="--")
    ax.annotate(
        "two descendants:\none division",
        (2, 0.03),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=9,
        color="0.35",
        va="bottom",
    )
    ax.set_xlim(0, 3.4)
    ax.set_ylim(0, 1.6)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("descendants read on a cell")
    ax.set_ylabel("penalty of the cell")
    ax.set_title("Three laws of the descendants, three penalties")

    # The cells that the penalty of Poisson reads above one division, among all the cells.
    from matplotlib.colors import LinearSegmentedColormap

    read = found["Poisson"]
    above = read > 2
    rng = np.random.default_rng(1)
    order = rng.permutation(len(x))[:150000]
    under = order[~above[order]]
    over = order[above[order]]
    over = over[np.argsort(read[over])]  # the largest families on top
    bx.scatter(*x[under].T, s=0.8, color="#d9d9d9", linewidths=0, rasterized=True)
    oranges = LinearSegmentedColormap.from_list("families", ["#f9b48f", "#f47230", "#8f3a0e", "#4a1c05"])
    image = bx.scatter(
        *x[over].T,
        c=read[over],
        s=2.2,
        cmap=oranges,
        vmin=2,
        vmax=max(4.0, np.ceil(read.max())),
        linewidths=0,
        rasterized=True,
    )
    bar = fig.colorbar(image, ax=bx, fraction=0.046, pad=0.02)
    bar.set_label("descendants read on the cell (grey: two at most)")
    bx.set_title(f"Penalty of Poisson: {above.mean():.1%} of the cells above two")
    bx.set_aspect("equal")
    bx.set_xlim(-2.6, 2.6)
    bx.set_ylim(-1.9, 2.2)
    bx.set_xticks([])
    bx.set_yticks([])

    # Among the cells of nearly the same true rate: the middle half of what is read, and its top.
    edges = np.quantile(rate, np.linspace(0, 1, 25))
    inside = [(rate >= lo) & (rate <= hi) for lo, hi in zip(edges[:-1], edges[1:])]
    middle = [np.median(rate[k]) for k in inside]
    ends = {"two chances of one half": -14, "Poisson": 8}
    for name, _, _, color in penalties()[:2]:
        low, mid, high, top = (
            np.array([np.quantile(found[name][k], q) for k in inside]) for q in (0.25, 0.5, 0.75, 0.99)
        )
        cx.fill_between(middle, low, high, color=color, alpha=0.22, linewidth=0)
        cx.plot(middle, mid, color=color, linewidth=2)
        cx.plot(middle, top, color=color, linewidth=1, linestyle=":")
        cx.annotate(
            name,
            (middle[-1], top[-1]),
            xytext=(6, ends[name]),
            textcoords="offset points",
            fontsize=9.5,
            color="0.15",
            va="center",
        )
    cx.plot([0.2, 1.9], [0.2, 1.9], color="0.4", linewidth=1, linestyle="--")
    cx.annotate("true rate", (0.6, 0.6), xytext=(8, -8), textcoords="offset points", fontsize=9, color="0.35")
    cx.axhline(2, color="0.5", linewidth=1, linestyle="--")
    cx.annotate("one division", (0.2, 2), xytext=(0, 4), textcoords="offset points", fontsize=9, color="0.35")
    cx.set_xlim(0.15, 2.75)
    cx.set_ylim(0, None)
    cx.set_xticks([0.5, 1, 1.5, 2])
    cx.set_xlabel("true mean number of descendants")
    cx.set_ylabel("descendants read on the plan")
    cx.set_title("Median, middle half and 99th percentile (dots)")
    for a in (ax, cx):
        a.grid(color="0.9", linewidth=0.6)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print("written:", args.out)


if __name__ == "__main__":
    main()
