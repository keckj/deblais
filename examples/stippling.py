# SPDX-License-Identifier: MIT OR Apache-2.0
"""Stippling: a picture drawn with dots of ink by optimal transport.

The picture is a discrete measure: one point per pixel, of mass its darkness.
The drawing is ``n`` dots of equal mass. Each iteration solves the exact
optimal transport between the dots and the pixels, then moves every dot to
the barycenter of the pixels it is matched with (the barycentric projection
``plan.map()``). Every solve gives each dot the same amount of ink, and the
dots spread, as in a capacity-constrained Lloyd algorithm: dense where the
picture is dark, sparse where it is light, with no clumps and no visible
grid.

    python examples/stippling.py                       # scikit-image's "camera"
    python examples/stippling.py photo.jpg --n 30000

Needs NumPy, Pillow and Matplotlib; scikit-image for the sample pictures.
"""

import argparse
import time

import numpy as np

import deblais


def load(name: str, size: int) -> np.ndarray:
    """Grayscale picture in [0, 1], at most ``size`` pixels on its longest side."""
    from PIL import Image

    try:
        image = Image.open(name)
    except (FileNotFoundError, OSError):
        from skimage import data

        image = Image.fromarray(getattr(data, name)())
    image = image.convert("L")
    image.thumbnail((size, size))
    return np.asarray(image, dtype=np.float64) / 255


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture", nargs="?", default="camera", help="file, or a scikit-image sample")
    parser.add_argument("--n", type=int, default=20_000, help="dots")
    parser.add_argument("--size", type=int, default=512, help="pixels on the longest side")
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--out", default="stippling.png")
    args = parser.parse_args()

    gray = load(args.picture, args.size)
    h, w = gray.shape
    ink = (1 - gray) ** 1.5  # a little contrast: light grays get almost no dots
    rows, cols = np.nonzero(ink > 1e-3)
    pixels = np.c_[cols + 0.5, h - rows - 0.5] / max(h, w)  # y pointing up, longest side 1
    b = ink[rows, cols] / ink[rows, cols].sum()

    # first dots: drawn at random with the ink as probability
    rng = np.random.default_rng(1)
    pick = rng.choice(len(b), args.n, p=b)
    dots = pixels[pick] + (rng.random((args.n, 2)) - 0.5) / max(h, w)
    a = np.full(args.n, 1 / args.n)

    snapshots = {0: dots.copy()}
    start = time.perf_counter()
    for k in range(1, args.iterations + 1):
        plan = deblais.solve(dots, pixels, a, b)
        moved = plan.map()
        step = np.sqrt(((moved - dots) ** 2).sum(1).mean()) * max(h, w)
        dots = moved
        snapshots[k] = dots.copy()
        print(f"iteration {k:2d}: {len(b):,} pixels, cost {plan.cost:.3e}, rms move {step:.3f} pixel")
    print(f"{args.iterations} transports in {time.perf_counter() - start:.1f} s")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = (0, 1, args.iterations)
    fig, axes = plt.subplots(1, len(shown) + 1, figsize=(4 * (len(shown) + 1), 4 * h / w + 0.4), layout="constrained")
    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=1, extent=(0, w / max(h, w), 0, h / max(h, w)))
    axes[0].set_title("picture", fontsize=10)
    for ax, k in zip(axes[1:], shown):
        p = snapshots[k]
        ax.scatter(p[:, 0], p[:, 1], s=0.6, c="black", linewidths=0, rasterized=True)
        ax.set_title("random dots" if k == 0 else f"after {k} transport{'s' * (k > 1)}", fontsize=10)
    for ax in axes:
        ax.set_xlim(0, w / max(h, w))
        ax.set_ylim(0, h / max(h, w))
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("white")
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
