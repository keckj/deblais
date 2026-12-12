# SPDX-License-Identifier: MIT OR Apache-2.0
"""Dispatching drivers to ride requests, when a long pickup is not worth it.

At rush hour a ride hailing service has free drivers and waiting requests
across a city, more of them than of the others in some districts. Each ride
earns a margin, and the empty drive to the rider costs per kilometre: a ride
whose pickup is longer than ``reach`` kilometres loses money. The service
does not have to serve every request nor to use every driver.

Unbalanced transport with unit masses takes this price. Each driver left
idle and each request left waiting pays the penalty ``reach / 2``, and the
cost is the pickup distance (``p=1``): no pickup is longer than ``reach``,
and the plan maximizes the margins less
the pickups. The usual rule, each request in turn takes the nearest free
driver, earns less. Its requests come in one random order, the same for
every margin.

    python examples/ride_dispatch.py
    python examples/ride_dispatch.py --drivers 20000 --riders 24000

Needs NumPy, SciPy and Matplotlib.
"""

import argparse
import time

import numpy as np
from scipy.spatial import cKDTree

import deblais


def city(count: int, weights, rng: np.random.Generator) -> np.ndarray:
    """Points in a city of 20 km: districts of given weights, and a uniform background."""
    districts = np.array([[0, 0], [5, 3], [-6, 4], [3, -6]])  # km
    spread = np.array([2.2, 1.4, 1.6, 1.8])
    inner = int(0.85 * count)
    pick = rng.choice(len(districts), inner, p=np.asarray(weights) / np.sum(weights))
    points = districts[pick] + rng.normal(size=(inner, 2)) * spread[pick, None]
    return np.clip(np.concatenate([points, rng.uniform(-10, 10, (count - inner, 2))]), -10, 10)


def dispatch(drivers: np.ndarray, riders: np.ndarray, reach: float, threads: int):
    """Pairs of the plan of largest margin: pickups shorter than reach, in km."""
    plan = deblais.unbalanced.solve(
        drivers,
        riders,
        np.ones(len(drivers)),
        np.ones(len(riders)),
        deblais.TV(reach / 2),
        p=1,
        options=deblais.Options(flows="integer", threads=threads),
    )
    return plan.source, plan.target


def nearest_first(drivers: np.ndarray, riders: np.ndarray, reach: float, order: np.ndarray):
    """Requests in the given order, each one taking the nearest free driver within reach."""
    tree, free = cKDTree(drivers), np.ones(len(drivers), bool)
    source, target = [], []
    for j in order:
        near = [i for i in tree.query_ball_point(riders[j], reach) if free[i]]
        if near:
            i = near[int(np.argmin(np.hypot(*(drivers[near] - riders[j]).T)))]
            free[i] = False
            source.append(i)
            target.append(j)
    return np.array(source, int), np.array(target, int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drivers", type=int, default=3000)
    parser.add_argument("--riders", type=int, default=3600)
    parser.add_argument("--reach", type=float, default=3.0, help="pickup, in km, that costs the margin of a ride")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="ride-dispatch.png")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    drivers = city(args.drivers, [3, 1, 1, 1], rng)  # many drivers downtown
    riders = city(args.riders, [1, 3, 2, 1], rng)  # many requests in two districts
    order = rng.permutation(len(riders))  # the order in which the requests come
    print(f"{args.drivers} free drivers, {args.riders} requests, a ride worth a pickup of {args.reach:g} km")

    def margin(source, target, reach):  # in km of pickup: the margins less the pickups
        return reach * len(source) - np.hypot(*(drivers[source] - riders[target]).T).sum()

    start = time.perf_counter()
    plan = dispatch(drivers, riders, args.reach, args.threads)
    seconds = time.perf_counter() - start
    greedy = nearest_first(drivers, riders, args.reach, order)
    for name, (source, target) in (("unbalanced transport", plan), ("nearest driver first", greedy)):
        pickup = np.hypot(*(drivers[source] - riders[target]).T)
        print(
            f"{name:21} {len(source)} rides, pickups of {pickup.mean():.2f} km on average, "
            f"{np.count_nonzero(pickup > 2.5 / 3 * args.reach)} longer than {2.5 / 3 * args.reach:g} km, "
            f"margin {margin(source, target, args.reach):,.0f} km"
        )
    print(f"one solve in {seconds:.2f} s")

    reaches = args.reach * np.geomspace(0.25, 4, 13)
    sweep = np.array(
        [
            [
                margin(*dispatch(drivers, riders, r, args.threads), r),
                margin(*nearest_first(drivers, riders, r, order), r),
            ]
            for r in reaches
        ]
    )

    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 0.9]})
    source, target = plan
    idle = np.setdiff1d(np.arange(len(drivers)), source)
    waiting = np.setdiff1d(np.arange(len(riders)), target)
    for i, j in zip(source, target):
        ax.plot(*np.column_stack([drivers[i], riders[j]]), color="0.2", linewidth=0.5)
    ax.scatter(*drivers[idle].T, s=3, color="#2980b9", label=f"idle drivers, {len(idle)}")
    ax.scatter(*riders[waiting].T, s=3, color="#c0392b", label=f"waiting requests, {len(waiting)}")
    ax.plot([], [], color="0.2", linewidth=0.8, label=f"pickups, {len(source)}")
    ax.set(
        xlim=(-10, 10),
        ylim=(-10, 10),
        xticks=[],
        yticks=[],
        aspect="equal",
        title=f"Rush hour: the dispatch of largest margin, pickups under {args.reach:g} km",
    )
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9, markerscale=2)

    bx.plot(reaches, 100 * (sweep[:, 0] / sweep[:, 1] - 1), color="#2c3e50", marker="o", markersize=3)
    bx.axvline(args.reach, color="#c0392b", linewidth=1, linestyle="--", label=f"this rush hour, {args.reach:g} km")
    bx.set(
        xscale="log",
        xlabel="pickup that costs the margin of a ride, km",
        ylim=(0, None),
        ylabel="margin of unbalanced transport over the nearest driver first, %",
        title="What the optimal dispatch earns more",
    )
    ticks = [1, 2, 3, 5, 10]
    bx.set_xticks(ticks, [f"{t:g}" for t in ticks])
    bx.minorticks_off()
    bx.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
