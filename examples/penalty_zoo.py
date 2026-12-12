# SPDX-License-Identifier: MIT OR Apache-2.0
"""A zoo of penalties: what each divergence keeps of two shapes.

Two shapes of uniform density lie apart, an ellipse and a crescent. An unbalanced transport ships
what is worth shipping and gives up the rest, at the price of a divergence D between the mass
that the plan keeps of a point, r (what it ships or receives), and the mass it had, a:

    min  sum_ij P_ij |x_i - y_j|^2  +  penalty * (sum_i D(r_i | a_i) + sum_j D(s_j | b_j)),
    r = P 1,   s = P^T 1.

At the optimum the plan keeps the fraction r / a = law(f / penalty) of a point of potential f,
where the law of the divergence solves D'(r | a) + f / penalty = 0, and is zero beyond the price
where that solution reaches zero. The divergence decides the tail of that law, and the tail draws
the picture:

- the total variation (Caffarelli-McCann, Figalli) keeps all or nothing, behind a free boundary;
- the chi-square of Pearson (robust transport, Balaji et al. 2020) and the power divergences of
  positive exponent (Cressie-Read, the q-exponentials of Tsallis) fade to an exact zero at a finite price, a wall:
  the free boundary stays, shaded;
- the Kullback-Leibler divergence (Liero-Mielke-Savare, Chizat et al.) never lets go of a point,
  and neither do the entropy of Fermi-Dirac, whose points hold twice their mass at most, the
  divergence of Jensen-Shannon, the distance of Hellinger and the entropy of Burg (the
  divergence of Itakura-Saito), with heavier and heavier tails.

The seven smooth ones are scaled to the same curvature at r = a: they agree on small changes of
mass and differ by their tails alone; the total variation has a corner there. Every plan is exact,
with its dual certificate. The total variation is solved as a partial transport, the seven others
through a sequence of quadratic problems tangent to their divergence.

    python examples/penalty_zoo.py
    python examples/penalty_zoo.py --points 100000 --penalty 0.02

Needs NumPy, SciPy, symox and Matplotlib, and a C++17 compiler for the penalties.
"""

import argparse
import time

import numpy as np

import deblais


def zoo():
    """Each divergence: its expression (None: built in), its law, and the color of its curve."""
    import symox as sp

    r, a = deblais.penalty_symbols()
    s = r / a
    cube = a * (sp.Rational(9, 4) * s ** sp.Rational(4, 3) - 3 * s + sp.Rational(3, 4))
    with np.errstate(all="ignore"):
        return [
            ("total variation", None, lambda q: (q < 1).astype(float), "#666666"),
            ("Pearson", a * (s - 1) ** 2 / 2, lambda q: np.maximum(1 - q, 0), "#257de0"),
            ("power 3", cube, lambda q: np.maximum(1 - q / 3, 0) ** 3, "#f47230"),
            (
                "Fermi-Dirac",
                a * (s * sp.log(s) + (2 - s) * sp.log(2 - s)) / 2,
                lambda q: 2 / (1 + np.exp(2 * q)),
                "#00b894",
            ),
            ("Kullback-Leibler", a * (s * sp.log(s) - s + 1), lambda q: np.exp(-q), "#f2a600"),
            (
                "Jensen-Shannon",
                2 * a * (s * sp.log(s) - (1 + s) * sp.log((1 + s) / 2)),
                lambda q: np.where(q > -2 * np.log(2), 1 / (2 * np.exp(q / 2) - 1), np.nan),
                "#ee7fac",
            ),
            (
                "Hellinger",
                2 * a * (sp.sqrt(s) - 1) ** 2,
                lambda q: np.where(q > -2, 1 / (1 + q / 2) ** 2, np.nan),
                "#008a17",
            ),
            ("Burg", a * (s - sp.log(s) - 1), lambda q: np.where(q > -1, 1 / (1 + q), np.nan), "#6a4ce2"),
        ]


def inside(c, r):
    """Whether the points (c, r) lie in the ellipse, on the left, and in the crescent, on the right."""
    ellipse = ((c - 0.27) / 0.17) ** 2 + ((r - 0.5) / 0.30) ** 2 < 1
    angle, radius = np.arctan2(r - 0.5, c - 0.62), np.hypot(r - 0.5, c - 0.62)
    crescent = (radius > 0.16) & (radius < 0.30) & (np.abs(angle) < 1.9) & (c >= 0.47)
    return ellipse, crescent


def shapes(points, seed=0):
    """Points drawn in an ellipse, on the left, and in a crescent, on the right."""
    rng = np.random.default_rng(seed)
    found = [np.empty((0, 2)), np.empty((0, 2))]
    while min(len(v) for v in found) < points:
        p = rng.random((4 * points, 2))
        ellipse, crescent = inside(p[:, 0], p[:, 1])
        found = [np.concatenate([found[0], p[ellipse]]), np.concatenate([found[1], p[crescent]])]
    return found[0][:points], found[1][:points]


def smooth(both, fraction, pixels=420, box=(0.07, 0.95, 0.06, 0.94)):
    """The kept fraction on a grid of pixels inside the shapes, averaged over the nearest points.

    Returns the log10 of the fraction (NaN outside the shapes) and where nothing is left.
    """
    from scipy.spatial import cKDTree

    c, r = np.meshgrid(np.linspace(box[0], box[1], pixels), np.linspace(box[2], box[3], pixels))
    ellipse, crescent = inside(c, r)
    shape = ellipse | crescent
    _, near = cKDTree(both).query(np.column_stack([c[shape], r[shape]]), k=8)
    values = fraction[near]
    level = np.full(c.shape, np.nan)
    level[shape] = np.log10(np.clip(values, 1e-3, 1)).mean(axis=1)
    empty = np.zeros(c.shape, dtype=bool)
    empty[shape] = (values == 0).mean(axis=1) > 0.5
    return level, empty


def kept(x, y, penalty, divergence, threads):
    """The fraction of its mass that each point keeps, its price, and the plan."""
    a, b = np.full(len(x), 1 / len(x)), np.full(len(y), 1 / len(y))
    if divergence is None:
        plan = deblais.unbalanced.solve(
            x, y, a, b, deblais.TV(penalty), options=deblais.Options(potentials=True, threads=threads)
        )
    else:
        plan = deblais.unbalanced.solve(
            x,
            y,
            a,
            b,
            deblais.Divergence(divergence, penalty),
            options=deblais.Options(potentials=True, threads=threads),
        )
    fraction = np.concatenate(
        [
            np.bincount(plan.source, plan.mass, minlength=len(x)) / a,
            np.bincount(plan.target, plan.mass, minlength=len(y)) / b,
        ]
    )
    return fraction, np.concatenate([plan.f, plan.g]) / penalty, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--points", type=int, default=40000, help="points of each shape")
    parser.add_argument(
        "--penalty", type=float, default=0.03, help="weight of the divergences, in the unit of the squared distances"
    )
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="penalty-zoo.png")
    args = parser.parse_args()

    x, y = shapes(args.points)
    both = np.concatenate([x, y])
    found = {}
    for name, divergence, law, color in zoo():
        began = time.perf_counter()
        fraction, price, plan = kept(x, y, args.penalty, divergence, args.threads)
        seconds = time.perf_counter() - began
        found[name] = fraction, price
        how = "built in" if divergence is None else f"{plan.stats['local_problems']} quadratic problems"
        print(
            f"{name:17s} {plan.status}, {seconds:5.1f} s ({how}), ships {plan.transported_mass:.3f}, "
            f"points left with nothing: {np.mean(fraction == 0):.0%}, most kept: x{fraction.max():.2f}"
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm

    blues = LinearSegmentedColormap.from_list("kept", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    norm = LogNorm(1e-3, 1)
    fig = plt.figure(figsize=(16, 6.6))
    grid = fig.add_gridspec(
        2,
        6,
        width_ratios=[1.55, 0.5, 1, 1, 1, 1],
        wspace=0.04,
        hspace=0.04,
        left=0.05,
        right=0.99,
        top=0.94,
        bottom=0.14,
    )

    # The laws, and on each the points of the two shapes: the kept fraction against the price.
    ax = fig.add_subplot(grid[:, 0])
    q = np.linspace(-0.9, 6.5, 2000)
    # Each name by its curve, where no other curve passes.
    labels = {
        "total variation": (1.05, 0.78, "left"),
        "Pearson": (0.88, 1.6e-2, "right"),
        "power 3": (2.55, 1.6e-3, "right"),
        "Fermi-Dirac": (3.75, 1.6e-3, "left"),
        "Kullback-Leibler": (6.6, 1.4e-3, "left"),
        "Jensen-Shannon": (6.6, 1.9e-2, "left"),
        "Hellinger": (6.6, 5.4e-2, "left"),
        "Burg": (6.6, 0.13, "left"),
    }
    for name, divergence, law, color in zoo():
        fraction, price = found[name]
        with np.errstate(all="ignore"):
            ax.plot(q, law(q), color=color, linewidth=1.8, zorder=3)
        if divergence is not None:
            # A few points of the plan, evenly spread along the curve, where the solver put them.
            seen = np.flatnonzero((fraction >= 1.2e-3) & (price > -0.95) & (price < 6.5))
            seen = seen[np.argsort(price[seen])]
            seen = seen[np.linspace(0, len(seen) - 1, 28).round().astype(int)]
            ax.scatter(price[seen], fraction[seen], s=20, color=color, edgecolors="white", linewidths=0.8, zorder=4)
        at, height, side = labels[name]
        ax.annotate(
            name,
            (at, height),
            ha=side,
            va="center",
            fontsize=9.5,
            color="0.15",
            xytext=(4 if side == "left" else -4, 0),
            textcoords="offset points",
            annotation_clip=False,
        )
    ax.set_yscale("log")
    ax.set_xlim(-1, 6.6)
    ax.set_ylim(1e-3, 2.5)
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1], ["1/1000", "1/100", "1/10", "all"])
    ax.minorticks_off()
    ax.set_xlabel("price of a point: its potential over the penalty")
    ax.set_ylabel("fraction of its mass that the point keeps")
    ax.set_title("The law of each divergence, and the points of the plans", fontsize=12)
    ax.grid(color="0.9", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    for k, (name, divergence, law, color) in enumerate(zoo()):
        bx = fig.add_subplot(grid[k // 4, 2 + k % 4])
        fraction = found[name][0]
        none = fraction == 0
        level, empty = smooth(both, fraction)
        box = (0.07, 0.95, 0.06, 0.94)
        grey = np.where(empty, 1.0, np.nan)
        bx.imshow(grey, extent=box, origin="lower", cmap=ListedColormap(["#e2e2e2"]), interpolation="nearest")
        image = bx.imshow(
            np.where(empty, np.nan, 10**level),
            extent=box,
            origin="lower",
            cmap=blues,
            norm=norm,
            interpolation="bilinear",
        )
        bx.plot([0.105], [0.875], "s", color=color, markersize=7)
        bx.text(0.135, 0.875, name, fontsize=11, va="center", color="0.1")
        bx.text(
            0.1,
            0.105,
            f"nothing left on {np.mean(none):.0%} of the points" if none.any() else "every point keeps some mass",
            fontsize=8.5,
            color="0.35",
            va="center",
        )
        bx.set_aspect("equal")
        bx.set_xlim(0.07, 0.95)
        bx.set_ylim(0.06, 0.94)
        bx.set_xticks([])
        bx.set_yticks([])
        for side in bx.spines.values():
            side.set_color("0.8")
    bar = fig.colorbar(
        image, cax=fig.add_axes([0.58, 0.085, 0.3, 0.018]), orientation="horizontal", ticks=[1e-3, 1e-2, 1e-1, 1]
    )
    bar.ax.set_xticklabels(["1/1000 or less", "1/100", "1/10", "all or more"])
    bar.ax.minorticks_off()
    bar.set_label("fraction of its mass that a point keeps (grey: nothing at all)")
    fig.savefig(args.out, dpi=200, facecolor="white")
    print("written:", args.out)


if __name__ == "__main__":
    main()
