# SPDX-License-Identifier: MIT OR Apache-2.0
"""Cut and fill: how much earth to move on a building site, and how far.

This is the problem of Monge (1781), the one the library is named after:
move the earth of the cuts (déblais) into the fills (remblais) with the
least work, the volume times the distance. A site is graded to a level
platform. Above the level the ground is cut, below it the hollows are
filled.

Hauling as much as possible, the whole fill, is not the cheapest plan. Past some distance it costs
less to leave the earth of a cut on a spoil heap, and to buy the earth of a
fill from a borrow pit nearby. Unbalanced transport takes these prices:
every cubic metre spoiled, and every cubic metre borrowed, costs the
penalty ``unbalanced``, here half the distance ``limit`` at which a hauled
cubic metre costs as much as one spoiled and one borrowed. The solver
chooses the volume to haul, and which earth moves: no shipment of the plan
travels further than ``limit``. One solve gives the plan of least price.

    python examples/earthworks.py
    python examples/earthworks.py --limit 250 --rows 120 --cols 180
    python examples/earthworks.py --demo    # also the data of the 3D view

Needs NumPy and Matplotlib.
"""

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import deblais

DEMO = Path(__file__).resolve().parents[1] / "docs/demo/earthworks"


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
    parser.add_argument(
        "--limit",
        type=float,
        default=400.0,
        help="distance, in metres, at which hauling costs as much as spoiling and borrowing",
    )
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--out", default="earthworks.png")
    parser.add_argument("--demo", action="store_true", help=f"also write the data of the 3D view to {DEMO}")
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

    def haul(limit: float):
        # Cells without earth to move take no part in the solve. p=1: the work is volume times distance.
        # A cubic metre spoiled and one borrowed cost limit / 2 each: a haul is worth it below limit.
        return deblais.unbalanced.solve_grid(
            cut, fill, deblais.TV(limit / 2), spacing=cell, p=1, options=deblais.Options(threads=args.threads)
        )

    # The cost of an unbalanced plan is the price of the work: hauling, spoiling and borrowing.
    def work(p, limit: float):  # the haul alone: the price less the volumes spoiled and borrowed
        return p.cost - limit / 2 * (cut.sum() + fill.sum() - 2 * p.transported_mass)

    start = time.perf_counter()
    plan = haul(args.limit)
    seconds = time.perf_counter() - start
    full = deblais.solve_grid(cut, fill, spacing=cell, mass=most, p=1, options=deblais.Options(threads=args.threads))
    limits = args.limit * np.linspace(0.1, 2.5, 25)
    sweep = [haul(limit) for limit in limits]
    hauled = plan.transported_mass

    shipped = np.bincount(plan.source, plan.mass, minlength=cut.size).reshape(cut.shape)
    received = np.bincount(plan.target, plan.mass, minlength=fill.size).reshape(fill.shape)
    everything = (full.cost + args.limit / 2 * (cut.sum() + fill.sum() - 2 * most)) / 1e3
    print(
        f"hauling everything: {most:,.0f} m3, {full.cost / most:.0f} m on average, marginal price "
        f"{full.potential_mass:.0f} m, price {everything:,.0f} m3.km"
    )
    print(
        f"hauling up to {args.limit:.0f} m: {hauled:,.0f} m3 ({100 * hauled / most:.0f} %), "
        f"{work(plan, args.limit) / hauled:.0f} m on average, price {plan.cost / 1e3:,.0f} m3.km"
    )
    print(f"  spoil {(cut - shipped).sum():,.0f} m3, borrow {(fill - received).sum():,.0f} m3")
    print(f"one solve of {np.count_nonzero(cut)} x {np.count_nonzero(fill)} cells in {seconds:.2f} s")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    extent = (0, cols * cell, rows * cell, 0)

    # The ground, and the depth to cut (red) or to fill (blue) on the site.
    ax.contour((c + 0.5) * cell, (r + 0.5) * cell, height, levels=12, colors="0.6", linewidths=0.5)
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
    stride = max(1, rows // 14)
    pick = (r % stride == stride // 2) & (c % stride == stride // 2) & (shipped > 0.5 * cut)
    bx.quiver(
        (c[pick] + 0.5) * cell,
        (r[pick] + 0.5) * cell,
        move[pick][:, 1],
        move[pick][:, 0],
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.003,
        color="0.1",
    )
    for color, label in (
        ((0.84, 0.37, 0.30), "cut, mostly hauled"),
        ((0.96, 0.80, 0.45), "cut, mostly spoiled"),
        ((0.30, 0.52, 0.74), "fill, mostly from the cuts"),
        ((0.75, 0.87, 0.93), "fill, mostly borrowed"),
    ):
        bx.plot([], [], "s", color=color, label=label)
    bx.plot([], [], marker=r"$\rightarrow$", linestyle="none", markersize=10, color="0.1", label="mean haul of a cut")
    bx.legend(fontsize=7, loc="lower left", ncol=2, framealpha=0.9)
    bx.set_title(f"Least price: {100 * hauled / most:.0f} % hauled, no further than {args.limit:.0f} m")
    for a in (ax, bx):
        a.set(xticks=[], yticks=[], xlim=(0, cols * cell), ylim=(rows * cell, 0))

    # The hauled volume against the limit: one solve each.
    cx.plot(
        limits,
        [100 * p.transported_mass / most for p in sweep],
        color="#2c3e50",
        marker="o",
        markersize=3,
        label="hauled volume, % of the largest haul",
    )
    cx.axvline(
        args.limit, color="#c0392b", linewidth=1, linestyle="--", label=f"limit of this site, {args.limit:.0f} m"
    )
    cx.set(
        xlabel="limit of an economical haul, m",
        ylabel="hauled volume, %",
        ylim=(0, 105),
        title="How much earth is worth its haul",
    )
    cx.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"figure: {args.out}")
    if args.demo:
        export(height, site, level, cut, fill, cell, limits, sweep, args.limit)


def export(height, site, level, cut, fill, cell, limits, sweep, limit) -> None:
    """The data of the 3D view: the ground, and the plan of every limit of the sweep."""
    rows, cols = height.shape
    assert rows * cols < 2**16
    rc = np.column_stack(np.unravel_index(np.arange(cut.size), cut.shape)).astype(float)
    masses, sources, targets, plans = [], [], [], []
    for lim, p in zip(limits, sweep):
        keep = p.mass > 1e-9 * p.mass.max()
        s, t, m = p.source[keep], p.target[keep], p.mass[keep]
        d = cell * np.hypot(*(rc[t] - rc[s]).T)
        hauled = float(m.sum())
        plans.append(
            {
                "limit": float(lim),
                "entries": int(keep.sum()),
                "hauled": hauled,
                "spoiled": float(cut.sum() - hauled),
                "borrowed": float(fill.sum() - hauled),
                "mean_haul": float(m @ d / hauled),
                "longest_haul": float(d.max()),
                "price": float(p.cost),
            }
        )
        masses.append(m.astype("<f4"))
        sources.append(s.astype("<u2"))
        targets.append(t.astype("<u2"))
    raw = b"".join(
        [height.astype("<f4").tobytes(), np.concatenate(masses).tobytes()]
        + [np.concatenate(a).tobytes() for a in (sources, targets)]
        + [site.astype("u1").tobytes()]
    )
    meta = {
        "deblais": deblais.__version__,
        "rows": rows,
        "cols": cols,
        "cell": cell,
        "level": float(level),
        "cut": float(cut.sum()),
        "fill": float(fill.sum()),
        "chosen": int(np.argmin(np.abs(limits - limit))),
        "plans": plans,
        "layout": "float32 height of every cell (row-major, m); float32 volume of every shipment, plan after plan; "
        "uint16 source cell of every shipment; uint16 target cell of every shipment; uint8 1 on the site",
        "data_sha256": hashlib.sha256(raw).hexdigest(),
    }
    DEMO.mkdir(parents=True, exist_ok=True)
    (DEMO / "earthworks.bin.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    (DEMO / "earthworks.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"3D view: {DEMO / 'earthworks.bin.gz'} ({len(raw) / 1e6:.2f} MB raw)")


if __name__ == "__main__":
    main()
