# SPDX-License-Identifier: MIT OR Apache-2.0
"""A palette within a range: color transfer when the two images differ in proportions.

A balanced transport gives a photograph the colors of a palette image in the exact proportions
of the palette, in the plan if not in the pixels drawn from it: a night sky that fills two thirds of the photograph takes two thirds of the
palette, the cream of a cup with the shadows. Ferradans, Papadakis, Peyre and Aujol (2014) relax
the proportions instead: every pixel of the photograph is recolored, and a color of the palette
is used between zero and `most` times its share.

Here the range is a penalty on the side of the palette alone, the entropy of mixing between what
a color gives, s, and what it has left to give, most * b - s:

    min  sum_ij P_ij |x_i - y_j|^2  +  penalty * sum_j D(s_j | b_j),      P 1 = a,   s = P^T 1,
    D(s | b) = b * (u log u + (most - u) log((most - u) / (most - 1))),   u = s / b.

It is zero at u = 1, bounded on the range and its slope is infinite at both ends: no price takes
a color past `most` times its share. At the optimum a color of potential g gives

    s / b = most / (1 + (most - 1) exp(g / penalty)),

a law of Fermi-Dirac, and the penalty is its temperature. As it goes to zero the penalty tends
to the range constraint of Chizat, Peyre, Schmitzer and Vialard (2018), zero on the range and
infinite out of it, the law to a step, and the plan to the transport of all of the photograph
into `most` times the palette: a partial transport, which deblais solves as such. The costs
check it: partial <= shipping <= shipping + penalty term <= partial + penalty * (the largest
value of D / b on the range).

The sources are fixed and the targets pay a penalty that is none of Kullback-Leibler, quadratic
or total variation: the plan is exact all the same, with its dual certificate.

    python examples/palette_range.py --threads 4              # sample images of scikit-image
    python examples/palette_range.py photo.jpg palette.jpg --most 4 --penalty 0.01

Needs NumPy, symox, Matplotlib, a C++17 compiler for the penalty, and Pillow (your own images)
or scikit-image (the sample images Rocket and Coffee, in the public domain or under CC0).
"""

import argparse
import math
import time

import numpy as np

import deblais


def load(name):
    """An RGB image as floats in [0, 1]: a file, or the name of a sample image of scikit-image."""
    if "." in name:
        from PIL import Image

        return np.asarray(Image.open(name).convert("RGB"), dtype=np.float64) / 255
    import skimage.data

    return getattr(skimage.data, name)()[..., :3].astype(np.float64) / 255


def color_cloud(image, bins):
    """The pixels grouped by cell of the RGB cube: mean color and share of each occupied cell,
    and the cell of every pixel."""
    rgb = image.reshape(-1, 3)
    q = np.minimum((rgb * bins).astype(np.int64), bins - 1)
    key = (q[:, 0] * bins + q[:, 1]) * bins + q[:, 2]
    cells, cell_of_pixel, count = np.unique(key, return_inverse=True, return_counts=True)
    mean = np.zeros((len(cells), 3))
    np.add.at(mean, cell_of_pixel, rgb)
    return mean / count[:, None], count / count.sum(), cell_of_pixel


def range_entropy(most):
    """The penalty of a color used s where its share is b, with a wall at most * b."""
    import symox

    s, b = deblais.penalty_symbols()
    u = s / b
    return b * (u * symox.log(u) + (most - u) * symox.log((most - u) / (most - 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", nargs="?", default="rocket", help="image to recolor (file or scikit-image sample)")
    parser.add_argument("palette", nargs="?", default="coffee", help="image whose colors are taken")
    parser.add_argument("--bins", type=int, default=64, help="cells per axis of the RGB cube")
    parser.add_argument(
        "--most", type=float, default=3.0, help="a color of the palette is used at most this many times its share"
    )
    parser.add_argument("--penalty", type=float, default=0.02, help="temperature of the range")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="palette_range.png", help="figure written")
    args = parser.parse_args()
    most = args.most
    if not most > 1:
        parser.error("--most must be above 1")

    photo, palette = load(args.photo), load(args.palette)
    x, a, cell_x = color_cloud(photo, args.bins)
    y, b, cell_y = color_cloud(palette, args.bins)
    print(f"{len(x):,} colors recolored with {len(y):,} colors, each used at most {most:g} times its share")

    def shipping(plan):
        return float(np.sum(plan.mass * np.sum((x[plan.source] - y[plan.target]) ** 2, axis=1)))

    options = deblais.Options(threads=args.threads)

    def timed(solve):
        start = time.perf_counter()
        plan = solve()
        return plan, time.perf_counter() - start

    balanced, seconds = timed(lambda: deblais.solve(x, y, a, b, options=options))
    print(f"  balanced               shipping {shipping(balanced):.6f}   {seconds:6.2f} s")
    # The limit of the range at temperature zero: all of the photograph into `most` times the palette.
    capacity, seconds = timed(lambda: deblais.solve(x, y, a, most * b, mass=1.0, options=options))
    print(f"  capacity (partial)     shipping {capacity.cost:.6f}   {seconds:6.2f} s")
    entropy = range_entropy(most)
    temperatures = sorted({args.penalty, args.penalty / 10, args.penalty * 10}, reverse=True)
    ranged = {}
    for penalty in temperatures:
        ranged_side = deblais.Divergence(entropy, penalty)  # the photograph keeps its masses, the palette is ranged
        plan, seconds = timed(
            lambda: deblais.unbalanced.solve(x, y, a, b, deblais.Fixed(), ranged_side, options=options)
        )
        ranged[penalty] = plan
        slack = penalty * most * math.log(max(most, most / (most - 1)))  # D / b at the ends of the range
        inside = capacity.cost - 1e-9 <= plan.cost <= capacity.cost + slack + 1e-9
        print(
            f"  range, penalty {penalty:<7g} shipping {shipping(plan):.6f}   {seconds:6.2f} s   cost {plan.cost:.6f} "
            f"{'in' if inside else 'OUT OF'} [{capacity.cost:.6f}, {capacity.cost + slack:.6f}]   "
            f"certificate {plan.stats['max_violation']:.1e}"
        )
    shown = ranged[args.penalty]

    def recolored(plan):
        # Each cell moves to the barycenter of the colors it is sent to, and its pixels with it.
        return np.clip(photo + (plan.map() - x)[cell_x].reshape(photo.shape), 0, 1)

    def use(plan):
        return np.bincount(plan.target, plan.mass, minlength=len(y)) / b

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, soft = "0.15", "0.4"
    blues = LinearSegmentedColormap.from_list("use", ["#ffffff", "#9cc4f1", "#257de0", "#0f3f7a", "#081f3f"])
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.4), layout="constrained")
    top = [
        (photo, "Photograph"),
        (recolored(balanced), "Balanced: the palette in its proportions"),
        (recolored(shown), f"Range: each color {most:g} times its share at most"),
        (recolored(capacity), "Temperature zero: a partial transport"),
    ]
    for ax, (image, title) in zip(axes[0], top):
        ax.imshow(image)
        ax.set_title(title, fontsize=11, color=ink)
        ax.axis("off")
    axes[1, 0].imshow(palette)
    axes[1, 0].set_title("Palette", fontsize=11, color=ink)
    axes[1, 0].axis("off")

    # The law of the range: what a color gives at the price g, for the three temperatures.
    ax = axes[1, 1]
    wide = 1.15 * float(np.max(np.abs(np.quantile(shown.g, [0.01, 0.99]))))
    g = np.linspace(-wide, wide, 2001)
    shades = ["#9cc4f1", "#257de0", "#0f3f7a"]
    with np.errstate(over="ignore"):
        for penalty, shade in zip(temperatures, shades):
            ax.plot(
                g, most / (1 + (most - 1) * np.exp(g / penalty)), color=shade, linewidth=2, label=f"penalty {penalty:g}"
            )
    ax.plot([-wide, 0, 0, wide], [most, most, 0, 0], color=ink, linewidth=1, linestyle="--", label="range constraint")
    # The colors of the palette under the penalty shown, each at its potential.
    ax.scatter(
        shown.g,
        use(shown),
        s=9,
        color="#257de0",
        edgecolors="white",
        linewidths=0.4,
        alpha=0.6,
        zorder=3,
        rasterized=True,
    )
    ax.axhline(1, color="0.6", linewidth=0.8)
    ax.annotate("its share", (-wide, 1), xytext=(3, 3), textcoords="offset points", fontsize=9, color=soft)
    ax.set_xlim(-wide, wide)
    ax.set_ylim(0, most * 1.08)
    ax.set_yticks(sorted({0.0, 1.0, most}))
    ax.set_xlabel("potential of a color of the palette", color=ink)
    ax.set_ylabel("times its share that the color is used", color=ink)
    ax.set_title(f"The law of the range, and the colors at penalty {args.penalty:g}", fontsize=11, color=ink)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=ink)
    ax.grid(color="0.9", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # What the photograph takes of the palette: each pixel of the palette by the use of its color.
    for ax, plan, title in (
        (axes[1, 2], shown, f"Use of the palette, penalty {args.penalty:g}"),
        (axes[1, 3], capacity, "Use of the palette, temperature zero"),
    ):
        used = use(plan)
        image = ax.imshow(used[cell_y].reshape(palette.shape[:2]), cmap=blues, vmin=0, vmax=most)
        ax.set_title(title, fontsize=11, color=ink)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("0.8")
    bar = fig.colorbar(image, ax=axes[1, 2:], fraction=0.025, pad=0.015, ticks=sorted({0.0, 1.0, most}))
    bar.set_label("times its share that a color is used")
    fig.savefig(args.out, dpi=150, facecolor="white")
    print("written:", args.out)


if __name__ == "__main__":
    main()
