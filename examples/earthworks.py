# SPDX-License-Identifier: MIT OR Apache-2.0
"""Cut and fill: how much earth to move on a building site, and how far.

This is the problem of Monge (1781), the one the library is named after:
move the earth of the cuts (déblais) into the fills (remblais) with the
least work, the volume times the distance. A site is graded to a level
platform. Above the level the ground is cut, below it the hollows are
filled.

Hauling everything is not the cheapest plan. Past some distance it costs
less to leave the earth of a cut on a spoil heap, and to buy the earth of a
fill from a borrow pit nearby. Partial transport hauls a volume ``m`` only,
and the solver chooses which earth moves. Its multiplier
``plan.potential_mass`` is the distance of the last cubic metre: no
shipment of the plan travels further. The haul of least total price is the
one whose multiplier equals the distance at which a cubic metre hauled
costs as much as one spoiled and one borrowed. It is found by bisection,
because the multiplier grows with ``m``.

    python examples/earthworks.py
    python examples/earthworks.py --limit 250 --rows 120 --cols 180

Needs NumPy and Matplotlib.
"""

import argparse
import time

import numpy as np

import deblais


def terrain(rows: int, cols: int, relief: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth hills: filtered noise, of standard deviation relief."""
    ky, kx = np.meshgrid(np.fft.fftfreq(rows), np.fft.fftfreq(cols), indexing="ij")
    spectrum = np.exp(-0.5 * (kx**2 + ky**2) * (2 * np.pi * 0.16 * cols) ** 2)
    z = np.fft.ifft2(np.fft.fft2(rng.normal(size=(rows, cols))) * spectrum).real
    return relief * z / z.std()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=80)
    parser.add_argument("--cols", type=int, default=120)
    parser.add_argument("--cell", type=float, default=10.0, help="side of a cell, in metres")
    parser.add_argument("--limit", type=float, default=400.0,
                        help="distance, in metres, at which hauling costs as much as spoiling and borrowing")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--out", default="earthworks.png")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rows, cols, cell = args.rows, args.cols, args.cell
    height = terrain(rows, cols, 3.0, rng)  # metres
    r, c = np.mgrid[:rows, :cols]
    site = ((c - cols / 2) / (0.38 * cols)) ** 2 + ((r - rows / 2) / (0.36 * rows)) ** 2 < 1
    level = np.quantile(height[site], 0.42)
    cut = np.where(site, np.maximum(height - level, 0), 0) * cell**2  # cubic metres
    fill = np.where(site, np.maximum(level - height, 0), 0) * cell**2
    most = min(cut.sum(), fill.sum())
    print(f"site of {site.sum() * cell**2 / 1e4:.0f} ha: {cut.sum():,.0f} m3 to cut, {fill.sum():,.0f} m3 to fill")

    def haul(volume: float):
        # Cells without earth to move take no part in the solve. p=1: the work is volume times distance.
        return deblais.solve_grid(cut, fill, spacing=cell, m=volume, p=1, threads=args.threads)

    start = time.perf_counter()
    # The multiplier grows with the volume: bisect for the last cubic metre worth its haul.
    lo, hi = 0.0, most
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if haul(mid).potential_mass <= args.limit else (lo, mid)
    plan, full = haul(lo), haul(most)
    volumes = most * np.linspace(0.04, 1, 25)
    sweep = [haul(v) for v in volumes]
    seconds = time.perf_counter() - start

    def price(p):  # in cubic metres times kilometres: hauling, then spoiling and borrowing the rest
        return (p.cost + args.limit * (most - p.transported_mass)) / 1e3

    shipped = np.bincount(plan.source, plan.mass, minlength=cut.size).reshape(cut.shape)
    received = np.bincount(plan.target, plan.mass, minlength=fill.size).reshape(fill.shape)
    print(f"hauling everything: {most:,.0f} m3, {full.cost / most:.0f} m on average, the last m3 over "
          f"{full.potential_mass:.0f} m, price {price(full):,.0f} m3.km")
    print(f"hauling up to {args.limit:.0f} m: {lo:,.0f} m3 ({100 * lo / most:.0f} %), {plan.cost / lo:.0f} m on average, "
          f"price {price(plan):,.0f} m3.km")
    print(f"  spoil {(cut - shipped).sum():,.0f} m3, borrow {(fill - received).sum():,.0f} m3")
    print(f"{14 + len(volumes)} solves of {np.count_nonzero(cut)} x {np.count_nonzero(fill)} cells in {seconds:.1f} s")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    extent = (0, cols * cell, rows * cell, 0)

    # The ground, and the depth to cut (red) or to fill (blue) on the site.
    ax.contour(c * cell, r * cell, height, levels=12, colors="0.6", linewidths=0.5)
    depth = np.where(site, height - level, np.nan)
    bound = np.nanmax(np.abs(depth))
    image = ax.imshow(depth, extent=extent, cmap="RdBu_r", vmin=-bound, vmax=bound)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="cut (+) and fill (-), m")
    ax.set_title("A site to grade to a level platform")

    # The haul: where the earth of each cut goes, and what stays out of the plan.
    rc = np.column_stack(np.unravel_index(np.arange(cut.size), cut.shape)).astype(float)
    move = np.zeros((cut.size, 2))
    np.add.at(move, plan.source, plan.mass[:, None] * (rc[plan.target] - rc[plan.source]))
    move = (move / np.maximum(shipped.reshape(-1, 1), 1e-300)).reshape(rows, cols, 2) * cell
    state = np.full((rows, cols, 4), 1.0)
    state[site] = (0.93, 0.93, 0.93, 1)
    state[shipped > 0.5 * cut] = (0.84, 0.37, 0.30, 1)  # hauled
    state[(cut > 0) & (shipped <= 0.5 * cut)] = (0.96, 0.80, 0.45, 1)  # spoiled
    state[received > 0.5 * fill] = (0.30, 0.52, 0.74, 1)  # filled by the haul
    state[(fill > 0) & (received <= 0.5 * fill)] = (0.75, 0.87, 0.93, 1)  # filled from a borrow pit
    bx.imshow(state, extent=extent)
    stride = max(1, rows // 20)
    pick = (r % stride == stride // 2) & (c % stride == stride // 2) & (shipped > 0.5 * cut)
    bx.quiver((c[pick] + 0.5) * cell, (r[pick] + 0.5) * cell, move[pick][:, 1], move[pick][:, 0],
              angles="xy", scale_units="xy", scale=1, width=0.003, color="0.1")
    for color, label in (((0.84, 0.37, 0.30), "cut, hauled"), ((0.96, 0.80, 0.45), "cut, spoiled"),
                         ((0.30, 0.52, 0.74), "fill, from the cuts"), ((0.75, 0.87, 0.93), "fill, borrowed")):
        bx.plot([], [], "s", color=color, label=label)
    bx.legend(fontsize=7, loc="lower left", ncol=2, framealpha=0.9)
    bx.set_title(f"Least price: {100 * lo / most:.0f} % hauled, no further than {args.limit:.0f} m")
    for a in (ax, bx):
        a.set(xticks=[], yticks=[], xlim=(0, cols * cell), ylim=(rows * cell, 0))

    # The distance of the last cubic metre, and the price of the whole work.
    cx.plot(volumes / 1e3, [p.potential_mass for p in sweep], color="#2c3e50", label="distance of the last m3 (multiplier)")
    cx.plot(volumes / 1e3, [p.cost / p.transported_mass for p in sweep], color="#2c3e50", linestyle=":", label="mean distance")
    cx.axhline(args.limit, color="#c0392b", linewidth=1, linestyle="--", label="limit of an economical haul")
    cx.axvline(lo / 1e3, color="0.5", linewidth=1, linestyle=":")
    cx.set(xlabel="hauled volume m, thousands of m3", ylabel="distance, m", title="How far the last cubic metre travels")
    dx = cx.twinx()
    dx.plot(volumes / 1e3, [price(p) for p in sweep], color="#27ae60", label="price of the work")
    dx.plot([lo / 1e3], [price(plan)], "o", color="#27ae60")
    dx.set_ylabel("price, m3.km", color="#27ae60")
    lines = cx.get_lines()[:3] + dx.get_lines()[:1]
    cx.legend(lines, [line.get_label() for line in lines], fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
