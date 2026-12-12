# SPDX-License-Identifier: MIT OR Apache-2.0
"""Rigid registration of a shape with a scan that holds a part of it.

A model, the outline of a glyph, must be placed on a scan of the same
shape. The scan was taken from another position, a part of the shape is
hidden, and the scan also holds points that belong to nothing: clutter.

The usual loop alternates two steps: match the points of the model with
points of the scan, then move the model by the rotation and the translation
that best fit the matched pairs. With balanced transport as the matching,
every point of the model must go somewhere and every point of the scan must
be served. The hidden part and the clutter then pull the model away.

Partial transport with unit capacities matches ``m`` pairs only, the
cheapest ones, and the solver chooses them: it leaves alone the hidden part
of the model and nearly all the clutter of the scan. ``m`` is the
number of points of the model that are expected in the scan. A value on the
low side is safe.

The loop converges to a pose near its start. It is started from every direction on
a few points, and the best poses are refined on all the points. The pose of
least matching cost is kept. Both matchings go through the same search.

    python examples/registration.py
    python examples/registration.py --text G --angle 60 --clutter 0.6

Needs NumPy, Pillow and Matplotlib.
"""

import argparse
import time

import numpy as np

import deblais


def outline(text: str, n: int, rng: np.random.Generator, size: int = 600) -> np.ndarray:
    """n points on the outline of a glyph, of height one."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    font = ImageFont.truetype(font_manager.findfont("DejaVu Serif:bold"), size)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (right - left + 20, bottom - top + 20), 0)
    ImageDraw.Draw(image).text((10 - left, 10 - top), text, fill=255, font=font)
    ink = np.asarray(image) > 127
    edge = ink & ~(np.asarray(image.filter(ImageFilter.MinFilter(3))) > 127)
    rows, cols = np.nonzero(edge)
    pick = rng.choice(len(rows), n, replace=len(rows) < n)
    points = np.column_stack([cols[pick], -rows[pick]]) + rng.random((n, 2))
    return (points - points.mean(0)) / ink.shape[0]


def rotation(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s], [s, c]])


def fit(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Rotation and translation that bring x onto y, in the least squares sense (Kabsch)."""
    w = w / w.sum()
    cx, cy = w @ x, w @ y
    u, _, vt = np.linalg.svd(((y - cy) * w[:, None]).T @ (x - cx))
    r = u @ np.diag([1.0, np.linalg.det(u @ vt)]) @ vt
    return r, cy - r @ cx


def angle_of(r: np.ndarray) -> float:
    return np.degrees(np.arctan2(r[1, 0], r[0, 0]))


def register(model: np.ndarray, scan: np.ndarray, overlap, r, t, threads: int, iterations: int = 40):
    """Alternate matching and fitting from the pose (r, t). overlap is None for balanced transport."""
    ones = (np.ones(len(model)), np.ones(len(scan)))
    for _ in range(iterations):
        moved = model @ r.T + t
        if overlap is None:
            plan = deblais.solve(moved, scan, options=deblais.Options(threads=threads))
        else:
            plan = deblais.solve(
                moved,
                scan,
                *ones,
                mass=int(overlap * len(model)),
                options=deblais.Options(flows="integer", threads=threads),
            )
        previous = r, t
        r, t = fit(model[plan.source], scan[plan.target], np.asarray(plan.mass, float))
        if np.allclose(r, previous[0], atol=1e-12) and np.allclose(t, previous[1], atol=1e-12):
            break
    return r, t, plan


def search(
    model: np.ndarray,
    scan: np.ndarray,
    overlap,
    threads: int,
    rng: np.random.Generator,
    coarse: int = 200,
    step: float = 20.0,
    shift: float = 0.2,
    keep: int = 4,
):
    """The loop converges to a pose near its start. Start it from many poses on a few points, then
    refine the best ones on all the points and keep the pose of least matching cost."""
    few_model = model[rng.choice(len(model), coarse, replace=False)]
    few_scan = scan[rng.choice(len(scan), coarse * len(scan) // len(model), replace=False)]
    size = np.ptp(model, axis=0).max()
    shifts = shift * size * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    starts = [
        (rotation(a), few_scan.mean(0) - rotation(a) @ few_model.mean(0) + s)
        for a in np.arange(0.0, 360.0, step)
        for s in shifts
    ]
    poses = sorted(
        (register(few_model, few_scan, overlap, r, t, threads) for r, t in starts), key=lambda pose: pose[2].cost
    )
    kept = []
    for r, t, _ in poses:  # distinct poses only
        if all(
            abs((angle_of(r) - angle_of(k[0]) + 180) % 360 - 180) > 5 or np.linalg.norm(t - k[1]) > 0.05 for k in kept
        ):
            kept.append((r, t))
        if len(kept) == keep:
            break
    return min((register(model, scan, overlap, r, t, threads) for r, t in kept), key=lambda pose: pose[2].cost)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", default="R", help="glyph to register")
    parser.add_argument("--n", type=int, default=1500, help="points of the model")
    parser.add_argument("--angle", type=float, default=130.0, help="rotation of the scan, in degrees")
    parser.add_argument("--hidden", type=float, default=0.35, help="part of the shape that the scan misses")
    parser.add_argument("--clutter", type=float, default=0.3, help="clutter points, per point of the shape in the scan")
    parser.add_argument("--overlap", type=float, default=0.5, help="part of the model expected in the scan")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="registration.png")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    model = outline(args.text, args.n, rng)
    # The scan: other points of the same outline, seen from elsewhere.
    truth_r, truth_t = rotation(args.angle), np.array([0.9, 0.35])
    shape = outline(args.text, args.n, rng)
    side = shape @ rotation(25.0)[0]
    seen = shape[side < np.quantile(side, 1 - args.hidden)]  # a straight edge hides the rest
    seen = seen @ truth_r.T + truth_t + 0.003 * rng.normal(size=seen.shape)
    lo, hi = seen.min(0) - 0.4, seen.max(0) + 0.4
    clutter = lo + (hi - lo) * rng.random((int(args.clutter * len(seen)), 2))
    scan = np.concatenate([seen, clutter])
    m = int(args.overlap * args.n)
    print(f"model: {args.n} points, scan: {len(seen)} points of the shape and {len(clutter)} of clutter, m = {m}")

    def error(r, t):
        return abs(angle_of(r @ truth_r.T)), np.sqrt(
            np.mean(np.sum((model @ r.T + t - model @ truth_r.T - truth_t) ** 2, axis=1))
        )

    results = {}
    for name, overlap in (("balanced transport", None), ("partial transport", args.overlap)):
        start = time.perf_counter()
        r, t, plan = results[name] = search(model, scan, overlap, args.threads, np.random.default_rng(args.seed))
        angle, distance = error(r, t)
        print(
            f"{name:20s} rotation off by {angle:6.2f} degrees, points off by {distance:.4f} (rms, glyph of height 1)"
            f"   {time.perf_counter() - start:.1f} s"
        )
    plan = results["partial transport"][2]
    print(f"matched pairs that end on clutter: {int(np.sum(plan.target >= len(seen)))} of {m}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    axes[0].scatter(*model.T, s=2, color="#2c3e50", label="model")
    axes[0].scatter(*seen.T, s=2, color="#e67e22", label="scan: the shape")
    axes[0].scatter(*clutter.T, s=2, color="0.65", label="scan: clutter")
    axes[0].set_title("A model and a scan of a part of it")
    axes[0].legend(fontsize=8, loc="lower right", markerscale=3)
    for ax, (name, (r, t, plan)) in zip(axes[1:], results.items()):
        moved = model @ r.T + t
        ax.scatter(*scan.T, s=2, color="0.65", label="scan")
        used = np.zeros(len(model), bool)
        used[plan.source] = True
        if name.startswith("partial"):
            ax.scatter(*moved[~used].T, s=2, color="#c0392b", label="model: left alone")
            ax.scatter(*moved[used].T, s=2, color="#2c3e50", label="model: matched")
            ax.legend(fontsize=8, loc="lower right", markerscale=3)
        else:
            ax.scatter(*moved.T, s=2, color="#2c3e50", label="model")
            ax.legend(fontsize=8, loc="lower right", markerscale=3)
        angle, distance = error(r, t)
        ax.set_title(f"{name.capitalize()}: off by {angle:.2f} degrees")
    for ax in axes:
        ax.set(aspect="equal", xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
