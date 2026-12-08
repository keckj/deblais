# SPDX-License-Identifier: MIT OR Apache-2.0
"""Free boundaries of partial transport: which part of each shape moves.

Two shapes of uniform density, an ellipse and a crescent, are apart. A
partial transport moves an amount ``m`` of the ellipse into the crescent
with the least total squared distance. The solver chooses which part of
each shape takes part: the active regions. For shapes apart, Caffarelli
and McCann (2010) proved that this choice is unique, that the active
regions grow with ``m``, and studied the regularity of their boundaries
inside the shapes: the free boundaries.

The script solves a sweep over ``m`` on a grid and colors each cell by the
smallest amount for which it is active. The multiplier
``plan.potential_mass`` is the price of the last unit moved, the squared
distance it travels.

    python examples/free_boundaries.py
    python examples/free_boundaries.py --size 160 --steps 10

Needs NumPy and Matplotlib.
"""

import argparse
import time

import numpy as np

import deblais


def shapes(size: int):
    """An ellipse on the left, a crescent on the right, on a grid of the unit square."""
    r, c = (np.mgrid[:size, :size] + 0.5) / size
    ellipse = ((c - 0.27) / 0.17) ** 2 + ((r - 0.5) / 0.30) ** 2 < 1
    angle, radius = np.arctan2(r - 0.5, c - 0.62), np.hypot(r - 0.5, c - 0.62)
    crescent = (radius > 0.16) & (radius < 0.30) & (np.abs(angle) < 1.9) & (c >= 0.47)
    return ellipse.astype(float), crescent.astype(float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=240, help="cells per side of the grid")
    parser.add_argument("--steps", type=int, default=19, help="amounts of the sweep")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="free-boundaries.png")
    args = parser.parse_args()

    a, b = shapes(args.size)
    most = min(a.sum(), b.sum())
    print(f"grid of {args.size} x {args.size}: {a.sum():.0f} cells in the ellipse, {b.sum():.0f} in the crescent")

    # From the largest amount down: each cell keeps the smallest amount for which it is active.
    fractions = np.linspace(0.05, 0.95, args.steps)
    first_a, first_b = np.full(a.shape, np.nan), np.full(b.shape, np.nan)
    prices, costs, seconds = [], [], []
    for fraction in fractions[::-1]:
        start = time.perf_counter()
        plan = deblais.solve_grid(a, b, spacing=1 / args.size, m=fraction * most, threads=args.threads)
        seconds.append(time.perf_counter() - start)
        shipped = np.bincount(plan.source, plan.mass, minlength=a.size).reshape(a.shape)
        received = np.bincount(plan.target, plan.mass, minlength=b.size).reshape(b.shape)
        first_a[shipped > 0.5] = fraction
        first_b[received > 0.5] = fraction
        prices.append(plan.potential_mass)
        costs.append(plan.cost / (fraction * most))
    prices, costs = prices[::-1], costs[::-1]
    print(f"{len(fractions)} partial transports ({plan.method}) in {sum(seconds):.1f} s, "
          f"{min(seconds):.1f} to {max(seconds):.1f} s each")
    print(f"the last unit moved travels {np.sqrt(prices[0]):.3f} at 5 %, {np.sqrt(prices[-1]):.3f} at 95 %")

    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 0.85]})
    still = np.zeros(a.shape + (4,))
    still[(a > 0) | (b > 0)] = (0.85, 0.85, 0.85, 1)  # the cells that never move in the sweep
    ax.imshow(still, extent=(0, 1, 1, 0))
    image = ax.imshow(np.where(a > 0, first_a, first_b), cmap="viridis_r", vmin=0, vmax=1, extent=(0, 1, 1, 0))
    for level in (0.25, 0.5, 0.75):  # the free boundaries of three amounts
        for first in (first_a, first_b):
            ax.contour((np.arange(args.size) + 0.5) / args.size, (np.arange(args.size) + 0.5) / args.size,
                       np.nan_to_num(first, nan=2.0), levels=[level + 1e-9], colors="white", linewidths=0.8)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="smallest amount for which the cell moves, share of the crescent")
    ax.set(xticks=[], yticks=[], title="Active regions, and the free boundaries at 25, 50 and 75 %")

    bx.plot(fractions, np.sqrt(prices), color="#2c3e50", marker="o", markersize=3,
            label="distance of the last unit, the square root of the multiplier")
    bx.plot(fractions, np.sqrt(costs), color="#27ae60", label="root mean squared distance")
    bx.set(xlabel="amount moved m, share of the crescent", ylabel="distance", ylim=(0, None),
           title="The price of the last unit grows with m")
    bx.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
