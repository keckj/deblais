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
smallest amount for which more than half of its mass moves. The multiplier
``plan.potential_mass`` is the marginal price of the amount: the derivative
of the least cost with respect to ``m``. It bounds the squared distance of
every shipment, and is not the squared distance of any particular one.

    python examples/free_boundaries.py
    python examples/free_boundaries.py --size 160 --steps 10
    python examples/free_boundaries.py --video free-boundaries.mp4

The video grows the amount step by step until the crescent is full, with
the plan of each step: where each block of cells of the ellipse sends its
mass. It needs ffmpeg.

Needs NumPy and Matplotlib.
"""

import argparse
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

import deblais


def shapes(size: int):
    """An ellipse on the left, a crescent on the right, on a grid of the unit square."""
    r, c = (np.mgrid[:size, :size] + 0.5) / size
    ellipse = ((c - 0.27) / 0.17) ** 2 + ((r - 0.5) / 0.30) ** 2 < 1
    angle, radius = np.arctan2(r - 0.5, c - 0.62), np.hypot(r - 0.5, c - 0.62)
    crescent = (radius > 0.16) & (radius < 0.30) & (np.abs(angle) < 1.9) & (c >= 0.47)
    return ellipse.astype(float), crescent.astype(float)


def sweep(a: np.ndarray, b: np.ndarray, fractions: np.ndarray, threads: int, block: int = 0):
    """One partial transport per amount.

    Returns the cells of each shape that move for each amount, the
    multipliers, the mean squared distances, the seconds of each solve and,
    with ``block``, the plan of each amount by blocks of ``block`` cells per
    side: a segment from the centre of what a block ships to the centre of
    where it goes.
    """
    size, most = a.shape[0], min(a.sum(), b.sum())
    moves_a, moves_b = np.zeros((len(fractions),) + a.shape, bool), np.zeros((len(fractions),) + b.shape, bool)
    prices, costs, seconds, segments = [], [], [], []
    for k, fraction in enumerate(fractions):
        start = time.perf_counter()
        plan = deblais.solve_grid(
            a, b, spacing=1 / size, mass=fraction * most, options=deblais.Options(threads=threads)
        )
        seconds.append(time.perf_counter() - start)
        shipped = np.bincount(plan.source, plan.mass, minlength=a.size)
        received = np.bincount(plan.target, plan.mass, minlength=b.size)
        moves_a[k], moves_b[k] = shipped.reshape(a.shape) > 0.5, received.reshape(b.shape) > 0.5
        prices.append(plan.potential_mass)
        costs.append(plan.cost / (fraction * most))
        if block:
            rows, cols = np.divmod(np.stack([plan.source, plan.target]), size)
            owner = np.unique(rows[0] // block * size + cols[0] // block, return_inverse=True)[1]
            total = np.bincount(owner, plan.mass)
            segments.append(
                np.stack(
                    [
                        np.bincount(owner, plan.mass * (v + 0.5) / size) / total
                        for v in (cols[0], rows[0], cols[1], rows[1])
                    ],
                    axis=1,
                ).reshape(-1, 2, 2)
            )
    return moves_a, moves_b, np.array(prices), np.array(costs), seconds, plan.method, segments


def first_amount(moves: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """The smallest amount for which each cell moves, NaN for the cells that never do."""
    first = np.full(moves.shape[1:], np.nan)
    for layer, fraction in zip(moves[::-1], fractions[::-1]):
        first[layer] = fraction
    return first


def draw(ax, bx, a, b, fractions, first, prices, costs, upto=None, moves=None, segments=None):
    """The figure of the whole sweep, or the frame of the amount ``upto`` of a film."""
    from matplotlib.collections import LineCollection

    size = a.shape[0]
    centers = (np.arange(size) + 0.5) / size
    still = np.zeros(a.shape + (4,))
    still[(a > 0) | (b > 0)] = (0.85, 0.85, 0.85, 1)  # the cells that do not move
    ax.imshow(still, extent=(0, 1, 1, 0))
    image = ax.imshow(
        first if upto is None else np.where(moves, first, np.nan), cmap="viridis_r", vmin=0, vmax=1, extent=(0, 1, 1, 0)
    )
    if upto is None:
        # The free boundaries of three amounts of the sweep, inside the shapes only.
        inside = np.ma.masked_where((a == 0) & (b == 0), np.nan_to_num(first, nan=2.0))
        levels = [fractions[np.argmin(np.abs(fractions - level))] for level in (0.25, 0.5, 0.75)]
        for level in levels:
            ax.contour(centers, centers, inside, levels=[level + 1e-9], colors="white", linewidths=1.6)
            ax.contour(centers, centers, inside, levels=[level + 1e-9], colors="black", linewidths=0.6)
        shown = ", ".join(f"{100 * level:.0f}" for level in levels[:-1])
        ax.set(title=f"Active regions, and the free boundaries at {shown} and {100 * levels[-1]:.0f} %")
    else:
        ax.add_collection(LineCollection(segments, colors="#2c3e50", linewidths=0.6, alpha=0.6))
        ax.set(title=f"m = {100 * fractions[upto]:.0f} % of the crescent: the active regions and the plan")
    ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(1, 0))

    shown = slice(None) if upto is None else slice(upto + 1)
    marker = {"marker": "o", "markersize": 3} if upto is None else {}
    bx.plot(
        fractions[shown],
        np.sqrt(prices[shown]),
        color="#2c3e50",
        **marker,
        label="square root of the marginal price potential_mass",
    )
    bx.plot(fractions[shown], np.sqrt(costs[shown]), color="#27ae60", label="root mean squared distance")
    if upto is not None:
        bx.plot(fractions[upto], np.sqrt(prices[upto]), "o", color="#2c3e50", markersize=5)
        bx.plot(fractions[upto], np.sqrt(costs[upto]), "o", color="#27ae60", markersize=5)
    bx.set(
        xlabel="amount moved m, share of the crescent",
        ylabel="distance",
        ylim=(0, None),
        title="The marginal price grows with m",
    )
    if upto is not None:  # the axes of the whole film
        bx.set(xlim=(0, 1.03), ylim=(0, 1.08 * np.sqrt(prices.max())))
    bx.legend(fontsize=8, loc="upper left")
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=240, help="cells per side of the grid")
    parser.add_argument("--steps", type=int, default=19, help="amounts of the sweep")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="free-boundaries.png")
    parser.add_argument("--video", help="also write an MP4 film of the growing amount (needs ffmpeg)")
    parser.add_argument("--frames", type=int, default=100, help="amounts of the film, up to the whole crescent")
    args = parser.parse_args()

    a, b = shapes(args.size)
    print(f"grid of {args.size} x {args.size}: {a.sum():.0f} cells in the ellipse, {b.sum():.0f} in the crescent")

    fractions = np.linspace(0.05, 0.95, args.steps)
    moves_a, moves_b, prices, costs, seconds, method, _ = sweep(a, b, fractions, args.threads)
    first = np.where(a > 0, first_amount(moves_a, fractions), first_amount(moves_b, fractions))
    print(
        f"{len(fractions)} partial transports ({method}) in {sum(seconds):.1f} s, "
        f"{min(seconds):.1f} to {max(seconds):.1f} s each"
    )
    print(f"square root of the marginal price: {np.sqrt(prices[0]):.3f} at 5 %, {np.sqrt(prices[-1]):.3f} at 95 %")
    leave = sum(np.count_nonzero(m[k] & ~m[k + 1]) for m in (moves_a, moves_b) for k in range(len(fractions) - 1))
    print(f"cells active at one amount and not at the next: {leave}")

    import matplotlib.pyplot as plt

    label = "smallest amount for which the cell moves, share of the crescent"  # more than half of its mass
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 0.85]})
    image = draw(ax, bx, a, b, fractions, first, prices, costs)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label=label)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"figure: {args.out}")

    if args.video:
        fractions = np.linspace(1 / args.frames, 1, args.frames)
        moves_a, moves_b, prices, costs, seconds, _, segments = sweep(
            a, b, fractions, args.threads, block=max(1, args.size // 24)
        )
        first = np.where(a > 0, first_amount(moves_a, fractions), first_amount(moves_b, fractions))
        print(f"film: {len(fractions)} partial transports in {sum(seconds):.1f} s")
        rate, hold = 20, 40
        with tempfile.TemporaryDirectory() as folder:
            frames = Path(folder)
            for k in range(len(fractions) + hold):
                j = min(k, len(fractions) - 1)  # the film rests on the largest amount
                ax.clear()
                bx.clear()
                draw(ax, bx, a, b, fractions, first, prices, costs, j, moves_a[j] | moves_b[j], segments[j])
                fig.savefig(frames / f"{k:04d}.png", dpi=120, facecolor="white")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-framerate",
                    str(rate),
                    "-i",
                    str(frames / "%04d.png"),
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-pix_fmt",
                    "yuv420p",
                    args.video,
                ],
                check=True,
            )
        print(f"video: {args.video}")


if __name__ == "__main__":
    main()
