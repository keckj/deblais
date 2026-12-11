# SPDX-License-Identifier: MIT OR Apache-2.0
"""Morphing: the grains of the word "deblais" move to the word "remblais".

Each word is drawn in a large font and filled with ``n`` grains of sand of
unit mass, spread uniformly over its letters. The optimal assignment between
the two sets of grains sends every grain of "deblais" to one grain of
"remblais" and minimizes the sum of the squared distances. Moving each grain
along a straight line to its partner, at constant speed, gives the
displacement interpolation of the two words (McCann): the shortest path
between them in the Wasserstein space.

    python examples/morph.py                          # figure with five steps
    python examples/morph.py --n 300000 --video morph.mp4

The video needs ffmpeg. Needs NumPy, Pillow and Matplotlib.
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np

import deblais


def word_cloud(text: str, n: int, rng: np.random.Generator, size: int = 400) -> np.ndarray:
    """``n`` points spread uniformly over the letters of ``text``, centered, of height about 1."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (right - left + 20, bottom - top + 20), 0)
    ImageDraw.Draw(image).text((10 - left, 10 - top), text, fill=255, font=font)
    ink = np.asarray(image, dtype=np.float64)
    rows, cols = np.nonzero(ink > 127)
    pick = rng.integers(0, len(rows), n)
    # a uniform point inside each chosen pixel, y pointing up
    p = np.c_[cols[pick] + rng.random(n), -(rows[pick] + rng.random(n))] / size
    return p - p.mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=float, default=100_000, help="grains per word")
    parser.add_argument("--source", default="deblais")
    parser.add_argument("--target", default="remblais")
    parser.add_argument("--out", default="morph.png", help="figure written")
    parser.add_argument("--video", help="also write an MP4 film of the morphing (needs ffmpeg)")
    args = parser.parse_args()
    n = int(args.n)

    rng = np.random.default_rng(1)
    x, y = word_cloud(args.source, n, rng), word_cloud(args.target, n, rng)
    start = time.perf_counter()
    plan = deblais.solve(x, y)  # uniform masses: an assignment
    sigma = plan.assignment()
    print(
        f"{n:,} grains per word, {plan.method}, {time.perf_counter() - start:.2f} s, "
        f"rms displacement {np.sqrt(plan.cost):.4f} (word height 1)"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # each grain keeps the color of its height in the first word
    color = plt.get_cmap("plasma")(0.1 + 0.8 * (x[:, 1] - x[:, 1].min()) / np.ptp(x[:, 1]))
    lo = np.minimum(x.min(0), y.min(0)) - 0.05
    hi = np.maximum(x.max(0), y.max(0)) + 0.05

    def draw(ax, t: float) -> None:
        p = (1 - t) * x + t * y[sigma]
        ax.scatter(p[:, 0], p[:, 1], s=0.15, c=color, linewidths=0, rasterized=True)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.axis("off")

    steps = (0, 0.25, 0.5, 0.75, 1)
    fig, axes = plt.subplots(len(steps), 1, figsize=(7, 1.6 * len(steps)), layout="constrained")
    for ax, t in zip(axes, steps):
        draw(ax, t)
        ax.text(lo[0], hi[1], f"t = {t:g}", va="top", fontsize=9, color="0.5")
    fig.savefig(args.out, dpi=200, transparent=True)
    print(f"wrote {args.out}")

    if args.video:
        frames = Path(args.video).with_suffix(".frames")
        frames.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 8 * (hi[1] - lo[1]) / (hi[0] - lo[0])))
        fig.subplots_adjust(0, 0, 1, 1)
        fig.patch.set_facecolor("black")
        count, hold = 120, 30
        for k in range(count + 2 * hold):
            s = min(max(k - hold, 0) / count, 1)
            ax.clear()
            draw(ax, s * s * (3 - 2 * s))  # ease in and out
            fig.savefig(frames / f"{k:04d}.png", dpi=160, facecolor="black")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "30",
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
        for f in frames.iterdir():
            f.unlink()
        frames.rmdir()
        print(f"wrote {args.video}")


if __name__ == "__main__":
    main()
