# SPDX-License-Identifier: MIT OR Apache-2.0
"""Particle tracking: linking detections that appear and vanish.

Particles are detected in successive frames of a flow. Between two frames
most of them moved a little, some left the field of view or were missed,
and new ones came in. Linking the frames is an assignment problem, but not
a balanced one: a particle without a counterpart must stay alone.

The number of links is not known, but their price is: a link is worth
making while it costs less than the squared largest displacement ``reach``.
Unbalanced transport with unit masses takes this price: each detection left
alone pays the penalty ``reach**2 / 2``, so a link is made while its
squared displacement is below ``reach**2``, and the links minimize the
total squared displacement. One solve gives them, with integer flows.

The same frames are linked by the usual greedy rule, the closest pairs
first, to compare both with the truth of the simulation.

    python examples/particle_tracking.py
    python examples/particle_tracking.py --n 5000 --frames 20
    python examples/particle_tracking.py --frames 48 --demo docs/demo/particle-tracking

The last one also writes the data of the interactive demo of the
documentation: the links of both rules for a range of largest displacements.

Needs NumPy, SciPy and Matplotlib.
"""

import argparse
import gzip
import json
import time
from pathlib import Path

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
    """Links of least total squared displacement, each shorter than reach."""
    a, b = np.ones(len(x)), np.ones(len(y))
    plan = deblais.unbalanced.solve(
        x, y, a, b, deblais.TV(reach**2 / 2), options=deblais.Options(flows="integer", threads=threads)
    )
    return plan.source, plan.target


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


def write_demo(folder: Path, frames, reach: float, threads: int) -> None:
    """The detections and the links of both rules for 33 largest displacements."""
    reaches = reach * np.geomspace(0.25, 4, 33)
    reaches[16] = reach
    # Detections sorted by particle: a link then joins close indices, and compresses.
    order = [np.argsort(ids, kind="stable") for _, ids in frames]
    rank = [np.argsort(o) for o in order]
    low, high = -0.01, 1.01
    parts = [np.round((x[o] - low) / (high - low) * 65535).astype("<u2") for (x, _), o in zip(frames, order)]
    parts += [ids[o].astype("<u4") for (_, ids), o in zip(frames, order)]
    errors = np.zeros((2, len(reaches), 3), int)  # made, wrong, missed: transport, then greedy
    possible, fastest, seconds = 0, 0.0, 0.0
    for k, ((x, ids), (y, next_ids)) in enumerate(zip(frames, frames[1:])):
        _, here, there = np.intersect1d(ids, next_ids, return_indices=True)
        possible += len(here)
        fastest = max(fastest, float(np.linalg.norm(y[there] - x[here], axis=1).max()))
        for row in range(2):
            for r, value in enumerate(reaches):
                start = time.perf_counter()
                source, target = link(x, y, value, threads) if row == 0 else greedy(x, y, value)
                if row == 0 and r == 16:
                    seconds += time.perf_counter() - start
                right, _ = score(source, target, ids, next_ids)
                errors[row, r] += len(source), len(source) - right, len(here) - right
                step = np.full(len(x), -32768, "<i2")  # alone
                step[rank[k][source]] = rank[k + 1][target] - rank[k][source]
                parts.append(step)
    raw = b"".join(part.tobytes() for part in parts)
    meta = {
        "counts": [len(x) for x, _ in frames],
        "span": [low, high],
        "reaches": [round(float(value), 6) for value in reaches],
        "reach": 16,
        "possible": possible,
        "fastest": round(fastest, 5),
        "seconds": round(seconds, 2),
        "errors": errors.tolist(),
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tracks.bin.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    (folder / "tracks.json").write_text(json.dumps(meta) + "\n")
    print(f"demo: {folder / 'tracks.bin.gz'} ({len(raw) / 1e6:.1f} MB raw), {folder / 'tracks.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=2000, help="particles in the field of view")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--step", type=float, default=0.1, help="time between two frames")
    parser.add_argument("--reach", type=float, default=0.015, help="largest displacement of a link")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="particle-tracking.png")
    parser.add_argument("--demo", type=Path, help="also write the data of the interactive demo in this folder")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    frames = simulate(args.n, args.frames, args.step, 0.001, 0.04, rng)

    start = time.perf_counter()
    links, totals = [], np.zeros((2, 3), int)  # right, made, possible: transport, then greedy
    for (x, ids), (y, next_ids) in zip(frames, frames[1:]):
        source, target = link(x, y, args.reach, args.threads)
        links.append((source, target))
        for row, (s, t) in enumerate(((source, target), greedy(x, y, args.reach))):
            right, possible = score(s, t, ids, next_ids)
            totals[row] += right, len(s), possible
    seconds = time.perf_counter() - start
    for name, (right, made, possible) in zip(("unbalanced transport", "closest pairs first"), totals):
        print(f"{name:20s} {made} links, {made - right} wrong, {possible - right} missed of {possible}")
    print(f"{len(links)} pairs of frames in {seconds:.1f} s (both methods)")

    # Both methods on the first two frames, for other largest displacements.
    (x, ids), (y, next_ids) = frames[0], frames[1]
    reaches = args.reach * np.geomspace(0.25, 4, 17)
    errors = np.zeros((2, len(reaches), 2))  # wrong, missed: transport, then greedy
    for k, reach in enumerate(reaches):
        for row, (s, t) in enumerate((link(x, y, reach, args.threads), greedy(x, y, reach))):
            right, possible = score(s, t, ids, next_ids)
            errors[row, k] = len(s) - right, possible - right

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
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        aspect="equal",
        xticks=[],
        yticks=[],
        title=f"{args.frames} frames, {args.n} particles: tracks, and the last births and deaths",
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # Wrong and missed links between the first two frames, against the largest displacement.
    for row, (name, color) in enumerate((("unbalanced transport", "#2c3e50"), ("closest pairs first", "#e67e22"))):
        bx.plot(
            reaches,
            errors[row, :, 0] + errors[row, :, 1],
            color=color,
            marker="o",
            markersize=3,
            label=f"{name}: wrong + missed",
        )
        bx.plot(reaches, errors[row, :, 0], color=color, linestyle=":", label=f"{name}: wrong")
    bx.axvline(
        args.reach, color="#c0392b", linewidth=1, linestyle="--", label=f"reach of the tracking above, {args.reach}"
    )
    bx.set(
        xlabel="largest displacement of a link",
        ylabel="links",
        xscale="log",
        yscale="log",
        title="First two frames: errors against the price of a link",
    )
    bx.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"figure: {args.out}")
    if args.demo:
        write_demo(args.demo, frames, args.reach, args.threads)


if __name__ == "__main__":
    main()
