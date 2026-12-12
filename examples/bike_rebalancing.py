# SPDX-License-Identifier: MIT OR Apache-2.0
"""Rebalancing bike stations overnight, with a crew that moves m bikes.

At the end of the day the stations of a bike sharing network are out of
balance: those of the centre are full, those of the outskirts are empty.
At night a crew takes bikes from the stations that hold too many to those
that miss some. The crew moves a known number of bikes, ``m``, fewer than
the network misses, so it has to choose: which stations to empty, which to
serve, and with which bikes.

Partial transport answers with a fixed transported mass: it moves ``m``
bikes with the least total distance, in whole bikes (``flows="integer"``).
Its multiplier ``plan.potential_mass`` is the marginal price of a bike: one
more bike in the van costs about that many more kilometres. It is the slope
of the work against ``m``, not the length of any route. A sweep
over ``m`` tells what a larger crew would bring.

    python examples/bike_rebalancing.py
    python examples/bike_rebalancing.py --bikes 600 --stations 2000

Needs NumPy and Matplotlib.
"""

import argparse
import time

import numpy as np

import deblais


def network(stations: int, rng: np.random.Generator):
    """Stations in a city of 8 km, and their surplus (> 0) or shortage (< 0) in the evening."""
    # Denser in the centre and along two corridors.
    centre = rng.normal(0, 1.3, size=(stations // 2, 2))
    t = rng.uniform(-3.8, 3.8, size=stations // 4)
    along = np.where(np.arange(t.size) % 2 == 0, 1, 0)[:, None]  # one corridor or the other
    corridors = along * np.column_stack([t, 0.6 * t]) + (1 - along) * np.column_stack([0.3 * t, t])
    corridors += rng.normal(0, 0.25, corridors.shape)
    spread = rng.uniform(-4, 4, size=(stations - len(centre) - len(corridors), 2))
    x = np.clip(np.concatenate([centre, corridors, spread]), -4, 4)
    # Commuters ride in to the centre in the morning and do not all ride back: the centre fills up,
    # the outskirts empty, with some noise.
    r = np.hypot(*x.T)
    balance = rng.poisson(6 * np.exp(-(r**2) / 3)) - rng.poisson(1.2 + 0.8 * (r / 4) ** 2)
    return x, balance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stations", type=int, default=1200)
    parser.add_argument("--bikes", type=int, default=500, help="bikes the crew moves tonight")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--out", default="bike-rebalancing.png")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    x, balance = network(args.stations, rng)
    full, empty = balance > 0, balance < 0
    a, b = balance[full].astype(float), -balance[empty].astype(float)
    y_full, y_empty = x[full], x[empty]
    print(
        f"{args.stations} stations: {int(a.sum())} bikes too many at {full.sum()} stations, "
        f"{int(b.sum())} missing at {empty.sum()}"
    )

    options = deblais.Options(threads=args.threads)

    def move(bikes: float, options=options):  # p=1: the work is bikes times kilometres
        return deblais.solve(y_full, y_empty, a, b, mass=bikes, p=1, options=options)

    start = time.perf_counter()
    plan = move(args.bikes, options.replace(flows="integer"))
    seconds = time.perf_counter() - start
    most = min(a.sum(), b.sum())
    amounts = np.linspace(0.05, 1, 20) * most
    sweep = [move(bikes) for bikes in amounts]
    total = time.perf_counter() - start

    served = np.bincount(plan.target, plan.mass, minlength=len(b))
    taken = np.bincount(plan.source, plan.mass, minlength=len(a))
    print(
        f"tonight: {int(plan.transported_mass)} bikes, {plan.cost:,.0f} bike.km, {plan.cost / args.bikes:.2f} km "
        f"on average, marginal price {plan.potential_mass:.2f} km, {np.count_nonzero(plan.mass)} trips"
    )
    print(
        f"  {np.count_nonzero(taken)} stations emptied of some bikes, {np.count_nonzero(served == b)} served in full, "
        f"{np.count_nonzero((served > 0) & (served < b))} in part, {np.count_nonzero(served == 0)} not at all"
    )
    print(
        f"moving all {most:.0f} bikes: {sweep[-1].cost:,.0f} bike.km, marginal price {sweep[-1].potential_mass:.2f} km"
    )
    print(f"one solve in {seconds:.2f} s, {1 + len(amounts)} solves in {total:.1f} s")

    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 0.9]})

    # The moves of tonight, and the stations left as they are.
    # Marker areas are numbers of bikes: a ring is what a station misses, its disc what it gets tonight.
    ax.scatter(*y_full.T, s=3 * a, color="#c0392b", alpha=0.35, linewidths=0, label="bikes too many")
    ax.scatter(*y_empty.T, s=3 * b, facecolors="none", edgecolors="#2980b9", linewidths=0.8, label="bikes missing")
    ax.scatter(
        *y_empty[served > 0].T, s=3 * served[served > 0], color="#2980b9", linewidths=0, label="bikes brought tonight"
    )
    for i, j, w in zip(plan.source, plan.target, plan.mass):
        ax.plot(*np.column_stack([y_full[i], y_empty[j]]), color="0.15", linewidth=0.25 + 0.12 * w, alpha=0.7)
    ax.set(
        xlim=(-4.1, 4.1),
        ylim=(-4.1, 4.1),
        xticks=[],
        yticks=[],
        aspect="equal",
        title=f"Tonight: {args.bikes} of the {int(b.sum())} missing bikes",
    )
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9, markerscale=0.8)

    # What a larger crew would bring: the work, and its slope tonight, the multiplier.
    bx.plot(amounts, [p.cost for p in sweep], color="#2c3e50", marker="o", markersize=3, label="work, bike.km")
    span = np.array([args.bikes - 0.2 * most, args.bikes + 0.2 * most])
    bx.plot(
        span,
        plan.cost + plan.potential_mass * (span - args.bikes),
        color="#27ae60",
        linewidth=1.2,
        label=f"slope tonight: potential_mass = {plan.potential_mass:.2f} km per bike",
    )
    bx.plot([args.bikes], [plan.cost], "o", color="#c0392b", label=f"tonight, {args.bikes} bikes")
    bx.set(xlabel="bikes moved m", ylabel="work, bike.km", title="What one more bike costs")
    bx.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
