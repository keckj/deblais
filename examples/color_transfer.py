# SPDX-License-Identifier: MIT OR Apache-2.0
"""Color transfer: give a photograph the colors of another one.

The colors of an image form a cloud of points of the RGB cube, one point per
pixel. The optimal transport between the colors of the photograph and those of
the palette image matches the two color distributions exactly, with the
least total squared displacement of the colors.

The pixels are grouped by color first, on a grid of ``bins**3`` cells of the
RGB cube: each cloud has one point per occupied cell, at the mean color of its
pixels, weighted by their number. The plan is then exact between the two
weighted clouds. Each cell moves to the barycenter of the colors it is sent to
(:meth:`deblais.Plan.map`), and its pixels move with it: the recolored
photograph comes close to the color distribution of the palette, a cell sent
to several colors taking their mean.

    python examples/color_transfer.py                          # sample images of scikit-image
    python examples/color_transfer.py photo.jpg palette.jpg --out recolored.png

Needs NumPy, Matplotlib, and Pillow (your own images) or scikit-image (the
sample images: Rocket, Coffee, Chelsea and Astronaut, all in the public domain
or under CC0).
"""

import argparse
import time

import numpy as np

import deblais


def load(name: str) -> np.ndarray:
    """An RGB image as floats in [0, 1]: a file, or the name of a sample image of scikit-image."""
    if "." in name:
        from PIL import Image

        return np.asarray(Image.open(name).convert("RGB"), dtype=np.float64) / 255
    import skimage.data

    return getattr(skimage.data, name)()[..., :3].astype(np.float64) / 255


def color_cloud(image: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Groups the pixels by cell of the RGB cube.

    :returns: the mean color of each occupied cell, its number of pixels, and the
        cell of every pixel (an index into the first two arrays).
    """
    rgb = image.reshape(-1, 3)
    q = np.minimum((rgb * bins).astype(np.int64), bins - 1)
    key = (q[:, 0] * bins + q[:, 1]) * bins + q[:, 2]
    cells, cell_of_pixel, count = np.unique(key, return_inverse=True, return_counts=True)
    mean = np.zeros((len(cells), 3))
    np.add.at(mean, cell_of_pixel, rgb)
    return mean / count[:, None], count.astype(np.float64), cell_of_pixel


def transfer(photo: np.ndarray, palette: np.ndarray, bins: int = 64) -> tuple[np.ndarray, deblais.Plan]:
    """The photograph recolored with the colors of the palette image."""
    x, a, cell_x = color_cloud(photo, bins)
    y, b, _ = color_cloud(palette, bins)
    # pixel counts: the totals differ when the images have different sizes
    plan = deblais.solve(x, y, a / a.sum(), b / b.sum())
    # Each cell moves to the barycenter of the colors it is sent to; its
    # pixels move with it, which keeps the shades inside a cell.
    shift = plan.map() - x
    return np.clip(photo + shift[cell_x].reshape(photo.shape), 0, 1), plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", nargs="?", default="rocket", help="image to recolor (file or scikit-image sample)")
    parser.add_argument("palette", nargs="?", default="coffee", help="image whose colors are taken")
    parser.add_argument("--bins", type=int, default=64, help="cells per axis of the RGB cube")
    parser.add_argument("--out", default="color_transfer.png", help="figure written")
    args = parser.parse_args()

    photo, palette = load(args.photo), load(args.palette)
    start = time.perf_counter()
    result, plan = transfer(photo, palette, args.bins)
    print(
        f"{plan.shape[0]:,} colors to {plan.shape[1]:,} colors, {plan.method}, "
        f"{time.perf_counter() - start:.2f} s, cost {plan.cost:.6f}"
    )

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, img, title in zip(axes, (photo, palette, result), ("photograph", "palette", "recolored")):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(args.out, dpi=150, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
