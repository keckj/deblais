# SPDX-License-Identifier: MIT OR Apache-2.0
"""Particle tracking: linking detections that appear and vanish.

Particles are detected in successive frames of a flow. Between two frames
most of them moved a little, some left the field of view or were missed,
and new ones came in. Linking the frames is an assignment problem, but not
a balanced one: a particle without a counterpart must stay alone.

Partial transport with unit capacities links exactly ``m`` pairs, those of
least total squared displacement. The number of links is not known, but
their price is: a link is worth making while it costs less than the squared
largest displacement ``d``. The optimal cost is a convex function of ``m``,
so the price of the ``m``-th link, ``cost(m) - cost(m - 1)``, grows with
``m``. It is the multiplier ``plan.potential_mass`` of a plan that ships
``m - 1/2``. A bisection finds the last link that is worth its price.

The same frames are linked by the usual greedy rule, the closest pairs
first, to compare both with the truth of the simulation.

    python examples/particle_tracking.py
    python examples/particle_tracking.py --n 5000 --frames 20

Needs NumPy, SciPy and Matplotlib.
"""

import argparse
import time

import numpy as np

import deblais


def velocity(x: np.ndarray) -> np.ndarray:
    """Two vortices that turn in opposite directions, in the unit square."""
    u = np.zeros_like(x)
    for (cx, cy), strength in (((0.33, 0.5), 1.0), ((0.72, 0.45), -0.8)):
        dx, dy = x[:, 0] - cx, x[:, 1] - cy
        swirl = strength * np.exp(-(dx**2 + dy**2) / 0.03)
        u[:, 0] -= swirl * dy
        u[:, 1] += swirl * dx
    return u


def simulate(n: int, frames: int, step: float, noise: float, loss: float, rng: np.random.Generator):
    """Detections of every frame, with the identity of each particle."""
    x, ids, born = rng.random((n, 2)), np.arange(n), n
    out = []
    for _ in range(frames):
        seen = rng.random(len(x)) > loss  # a detector misses some particles
        out.append((x[seen] + noise * rng.normal(size=(seen.sum(), 2)), ids[seen]))
        x = x + step * velocity(x)
        inside = np.all((x >= 0) & (x <= 1), axis=1) & (rng.random(len(x)) > loss)  # some vanish
        fresh = rng.random((n - inside.sum(), 2))  # and new ones appear
        x, ids = np.concatenate([x[inside], fresh]), np.concatenate([ids[inside], born + np.arange(len(fresh))])
        born += len(fresh)
    return out


def link(x: np.ndarray, y: np.ndarray, reach: float, threads: int):
    """Pairs of the partial assignment whose last link costs at most reach^2."""
    a, b = np.ones(len(x)), np.ones(len(y))

    def price(m: int) -> float:  # of the m-th link
        return deblais.solve(x, y, a, b, m=m - 0.5, threads=threads).potential_mass

    lo, hi = 0, min(len(x), len(y))  # the price of link lo is within reach, not the one of hi + 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if price(mid) <= reach**2 else (lo, mid - 1)
    plan = deblais.solve(x, y, a, b, m=lo, flows="integer", threads=threads)
    return plan.source, plan.target, price


def greedy(x: np.ndarray, y: np.ndarray, reach: float):
    """The closest pairs first, each detection in one pair at most."""
    from scipy.spatial import cKDTree

    pairs = cKDTree(x).sparse_distance_matrix(cKDTree(y), reach, output_type="ndarray")
    pairs = pairs[np.argsort(pairs["v"])]
    free_x, free_y = np.ones(len(x), bool), np.ones(len(y), bool)
    source, target = [], []
    for i, j in zip(pairs["i"], pairs["j"]):
        if free_x[i] and free_y[j]:
            free_x[i] = free_y[j] = False
            source.append(i)
            target.append(j)
    return np.array(source), np.array(target)


def score(source, target, ids, next_ids):
    """Links that join a particle with itself, and the number of such pairs."""
    right = int(np.sum(ids[source] == next_ids[target]))
    return right, len(np.intersect1d(ids, next_ids))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=2000, help="particles in the field of view")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--step", type=float, default=0.1, help="time between two frames")
    parser.add_argument("--reach", type=float, default=0.015, help="largest displacement of a link")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="particle-tracking.png")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    frames = simulate(args.n, args.frames, args.step, 0.001, 0.04, rng)

    start = time.perf_counter()
    links, totals = [], np.zeros((2, 3), int)  # right, made, possible: transport, then greedy
    for (x, ids), (y, next_ids) in zip(frames, frames[1:]):
        source, target, price = link(x, y, args.reach, args.threads)
        links.append((source, target))
        for row, (s, t) in enumerate(((source, target), greedy(x, y, args.reach))):
            right, possible = score(s, t, ids, next_ids)
            totals[row] += right, len(s), possible
    seconds = time.perf_counter() - start
    for name, (right, made, possible) in zip(("partial transport", "closest pairs first"), totals):
        print(f"{name:20s} {made} links, {made - right} wrong, {possible - right} missed of {possible}")
    print(f"{len(links)} pairs of frames in {seconds:.1f} s (both methods)")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1, 0.8]})
    # Tracks: the links of every pair of frames, colored by time.
    for k, (source, target) in enumerate(links):
        segments = np.stack([frames[k][0][source], frames[k + 1][0][target]], axis=1)
        ax.add_collection(LineCollection(segments, colors=[plt.cm.viridis(k / max(1, len(links) - 1))], linewidths=0.9))
    # Births and deaths between the last two frames.
    source, target = links[-1]
    alone = np.setdiff1d(np.arange(len(frames[-2][0])), source)
    fresh = np.setdiff1d(np.arange(len(frames[-1][0])), target)
    ax.scatter(*frames[-2][0][alone].T, s=14, marker="x", color="#c0392b", linewidths=0.9, label="vanished")
    ax.scatter(*frames[-1][0][fresh].T, s=12, facecolors="none", edgecolors="#e67e22", linewidths=0.9, label="appeared")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[],
           title=f"{args.frames} frames, {args.n} particles: tracks, and the last births and deaths")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # The price of the m-th link between the first two frames.
    (x, ids), (y, next_ids) = frames[0], frames[1]
    count = len(links[0][0])
    amounts = np.unique(np.linspace(count - 120, min(len(x), len(y)), 41).astype(int))
    _, _, price = link(x, y, args.reach, args.threads)
    prices = [np.sqrt(price(int(m))) for m in amounts]
    bx.plot(amounts, prices, color="#2c3e50", marker="o", markersize=3)
    bx.axhline(args.reach, color="#c0392b", linewidth=1, linestyle="--", label="largest displacement of a link")
    bx.axvline(count, color="0.5", linewidth=1, linestyle=":", label=f"{count} links")
    bx.axvline(len(np.intersect1d(ids, next_ids)), color="#27ae60", linewidth=1, label="particles in both frames")
    bx.set(xlabel="number of links m", ylabel="displacement of the m-th link", yscale="log",
           title="First two frames: the price of one more link")
    bx.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
