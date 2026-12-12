"""Prices of a grain between farms and towns: a quadratic penalty.

Farms spread over a country 500 km wide sell a grain to the households of a dozen towns. At a
reference price, the same everywhere, each farm would grow one tonne and each household would
buy one. But the grain travels by road, at so much per tonne and per kilometre, so the price
cannot be the same everywhere: it is higher in the towns than at the farms that feed them, by
the freight between them at most. A farm that is paid less grows less, a household that pays
more buys less, each along a straight line: a supply and a demand curve.

The prices where every market clears are the potentials of an unbalanced transport whose
penalty is quadratic (Samuelson, 1952; Takayama and Judge, 1964):

    min  sum_ij P_ij C_ij  +  (supply / 2) sum_i (s_i - a_i)^2  +  (demand / 2) sum_j (d_j - b_j)^2,

with s = P 1 the tonnes sold, d = P^T 1 the tonnes bought, a and b the tonnes at the reference
price, and the two penalties the inverses of the slopes of the curves. At the optimum
s_i = max(0, a_i - f_i / supply) and d_j = max(0, b_j - g_j / demand): the farm is paid the
reference price minus f_i, the household pays the reference price plus g_j. The quadratic
penalty is the one of a straight curve: a quantity moves in proportion to its price, and reaches
zero at a finite price, where the farm stops growing.

    python examples/grain_markets.py
    python examples/grain_markets.py --farms 50000 --freight 0.2
"""

import argparse
import time

import numpy as np

import deblais

WIDTH = 500.0  # km
PRICE = 200.0  # reference price, euros per tonne


def country(farms, towns=12, seed=3):
    """Farms, households and the town of each household, in kilometres."""
    rng = np.random.default_rng(seed)
    x = WIDTH * rng.random((farms, 2))
    centre = WIDTH * (0.08 + 0.56 * rng.random((towns, 2)))  # the north-east has no town
    size = rng.uniform(0.5, 2.0, towns)
    town = rng.choice(towns, farms, p=size / size.sum())
    y = centre[town] + 5.0 * rng.normal(size=(farms, 2))
    return x, y, centre, town


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--farms", type=int, default=20000, help="farms, and as many households")
    parser.add_argument("--freight", type=float, default=0.4, help="euros per tonne and per kilometre")
    parser.add_argument("--supply", type=float, default=3.0, help="elasticity of the supply at the reference price")
    parser.add_argument("--demand", type=float, default=0.5, help="elasticity of the demand at the reference price")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--out", default="grain-markets.png")
    args = parser.parse_args()

    x, y, centre, town = country(args.farms)
    n = len(x)
    began = time.perf_counter()
    # The cost is the freight, in euros per tonne: the distance (p=1) in kilometres times the rate.
    # A tonne at the reference price for each farm and each household; the penalty of a side is
    # the price that takes one tonne off its curve.
    plan = deblais.unbalanced.solve(
        args.freight * x,
        args.freight * y,
        np.ones(n),
        np.ones(n),
        deblais.L2(PRICE / args.supply),
        deblais.L2(PRICE / args.demand),
        p=1,
        options=deblais.Options(threads=args.threads),
    )
    seconds = time.perf_counter() - began
    src, tgt, flow = plan.source, plan.target, plan.mass
    sold = np.bincount(src, weights=flow, minlength=n)
    farm_price, town_price = PRICE - plan.f, PRICE + plan.g
    idle = sold == 0
    haul = np.hypot(*(x[src] - y[tgt]).T)
    print(f"{n} farms and {n} households, {seconds:.1f} s, {plan.status}, {len(flow)} routes")
    print(
        f"sold {sold.sum():.0f} t of {n} at the reference price, {idle.sum()} farms stop growing, "
        f"mean haul {np.average(haul, weights=flow):.0f} km"
    )
    print(
        f"price at the farms {farm_price[~idle].min():.0f} to {farm_price.max():.0f}, in the towns {town_price.min():.0f} to {town_price.max():.0f} euros per tonne"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1.12, 1, 0.85]})
    span = max(PRICE - farm_price[~idle].min(), town_price.max() - PRICE, farm_price.max() - PRICE)
    look = dict(cmap="RdBu_r", vmin=PRICE - span, vmax=PRICE + span, linewidths=0, rasterized=True)
    ax.scatter(*x[idle].T, s=2.5, color="0.78", linewidths=0, rasterized=True)
    image = ax.scatter(*x[~idle].T, c=farm_price[~idle], s=2.5, **look)
    ax.scatter(*y.T, c=town_price, s=2.5, **look)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02).set_label("price, euros per tonne")
    ax.plot([], [], "o", color="0.78", markersize=5, label=f"{idle.sum():,} farms that stop growing")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="none", fontsize=9)
    ax.set_title("The price where every market clears")

    segments = np.stack([x[src], y[tgt]], 1)
    bx.add_collection(LineCollection(segments, colors="#2c3e50", linewidths=0.12, alpha=0.22, rasterized=True))
    bx.scatter(*x[idle].T, s=2.5, color="0.78", linewidths=0, rasterized=True)
    bx.scatter(*centre.T, s=26, color="#c0392b", edgecolors="white", linewidths=0.8, zorder=3)
    bx.plot([], [], "o", color="#c0392b", markersize=6, label="towns")
    bx.plot([], [], "-", color="#2c3e50", linewidth=1, label=f"{len(src):,} shipments")
    bx.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="none", fontsize=9)
    bx.set_title("Who feeds which town")
    for a in (ax, bx):
        a.set_aspect("equal")
        a.set_xlim(0, WIDTH)
        a.set_ylim(0, WIDTH)
        a.set_xticks([])
        a.set_yticks([])

    # Each farm against the town it sells the most to, all its shipments to that town summed.
    towns = len(centre)
    per_town = np.bincount(src * towns + town[tgt], weights=flow, minlength=n * towns).reshape(n, towns)
    main_town = np.where(per_town.max(axis=1) > 0, per_town.argmax(axis=1), -1)
    selling = main_town >= 0
    away = np.hypot(*(x[selling] - centre[main_town[selling]]).T)
    cx.scatter(away, farm_price[selling], s=1.5, color="#2c3e50", alpha=0.35, linewidths=0, rasterized=True)
    reach = np.array([0.0, away.max()])
    top = farm_price[selling].max()
    cx.plot(reach, top - args.freight * reach, color="#c0392b", linewidth=1.5, linestyle="--")
    cx.annotate(
        f"guide of slope the freight,\n{args.freight:g} euros per tonne and km",
        (reach[1] * 0.42, top - args.freight * reach[1] * 0.42),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=9,
        color="0.2",
    )
    floor = PRICE - PRICE / args.supply
    cx.axhline(floor, color="0.5", linewidth=1)
    cx.annotate(
        "below this price a farm grows nothing",
        (0, floor),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=9,
        color="0.35",
    )
    cx.set_xlabel("distance from the farm to the centre of its town, km")
    cx.set_ylabel("price paid to the farm, euros per tonne")
    cx.set_title("One band per town, at the slope of the freight")
    cx.grid(color="0.9", linewidth=0.6)
    for side in ("top", "right"):
        cx.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print("written:", args.out)


if __name__ == "__main__":
    main()
