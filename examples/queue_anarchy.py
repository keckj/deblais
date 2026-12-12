# SPDX-License-Identifier: MIT OR Apache-2.0
"""Queues and the price of anarchy: a penalty that is a waiting line.

The inhabitants of a city go to one of a few counters (post offices, supermarkets). Each one
pays the way there and the time spent at the counter, which grows with the crowd: a counter
that serves at the rate mu and receives the customers at the rate s keeps each of them a time
1 / (mu - s) on average, service included, the time in an M/M/1 queue (Poisson arrivals, one
server, exponential service). Nobody can be served above the
rate mu. Crippa, Jimenez and Pratelli (2009) pose the choice of the counters as a transport
with a penalty on what each counter receives, and compare two plans:

- the optimum, the least total time,

      min  sum_ij P_ij |x_i - y_j|  +  weight * sum_j s_j / (mu_j - s_j),      P 1 = a,   s = P^T 1;

- the equilibrium of Wardrop (1952), where each inhabitant goes where the way and the wait
  cost them the least. It is the minimum of another transport (Beckmann's potential), whose
  penalty is the integral of the wait,

      min  sum_ij P_ij |x_i - y_j|  -  weight * sum_j log(1 - s_j / mu_j).

Both penalties have a ceiling at s = mu and their minimum at an empty counter: neither is a
divergence of the usual kind, and both go through `penalty=` as they are written. The ratio
of the total times of the two plans is the price of anarchy.

The weight is the time between two arrivals: a city with more inhabitants and counters as
fast in proportion has a smaller one. As it goes to zero the optimum tends to a partial
transport, the transport into the rates of the counters, and its queues cost nothing. The
equilibrium does not: at a counter that is full the queue grows until it costs what the
counter saves on the way, which is minus the potential of the counter in the partial transport.
The price of anarchy of a large city is read on that one plan.

    python examples/queue_anarchy.py --threads 4
    python examples/queue_anarchy.py --inhabitants 100000 --weight 0.01

Needs NumPy, symox and Matplotlib, and a C++17 compiler for the penalties.
"""

import argparse
import math
import time

import numpy as np

import deblais

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SPARE = 1.25  # the rates of the counters, over the demand


def city(inhabitants, seed=0):
    """The inhabitants, eight counters, and the share of the demand that each counter is built for."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0.50, 0.52], [0.22, 0.72], [0.78, 0.30], [0.27, 0.24], [0.74, 0.76]])
    shares = np.array([0.42, 0.17, 0.17, 0.12, 0.12])
    spread = np.array([0.12, 0.07, 0.08, 0.06, 0.07])
    which = rng.choice(len(centers), inhabitants, p=shares)
    x = np.clip(centers[which] + spread[which, None] * rng.standard_normal((inhabitants, 2)), 0.0, 1.0)
    # Two counters downtown, one in each district, two on the roads between them.
    y = np.array(
        [[0.46, 0.56], [0.57, 0.45], [0.21, 0.74], [0.80, 0.28], [0.26, 0.22], [0.75, 0.78], [0.50, 0.85], [0.52, 0.16]]
    )
    built = np.array([0.15, 0.15, 0.13, 0.13, 0.11, 0.11, 0.11, 0.11])
    return x, y, built / built.sum()


def penalties():
    """The penalty of the optimum and that of the equilibrium, on the load r of a counter built for a."""
    import symox as sp

    r, a = deblais.penalty_symbols()
    rate = SPARE * a
    return {"optimum": r / (rate - r), "equilibrium": -sp.log(1 - r / rate)}


def read(plan, way, rates, weight, tolled):
    """Loads, the way and the queue of an inhabitant on average, and the most that one of them loses on their best choice.

    The time at a counter is weight / (rate - load). The toll of a counter is the time that one more customer
    there costs the others: with the tolls (tolled), the optimum is an equilibrium as well.
    """
    load = np.bincount(plan.target, weights=plan.mass, minlength=len(rates))
    wait = weight / (rates - load)
    toll = load * wait / (rates - load)
    price = wait + toll if tolled else wait
    travel = float((plan.mass * way[plan.source, plan.target]).sum())
    regret = float((way[plan.source, plan.target] + price[plan.target] - (way + price[None]).min(1)[plan.source]).max())
    return {
        "load": load,
        "travel": travel,
        "queue": float((load * wait).sum()),
        "regret": regret,
        "toll": toll,
        "plan": plan,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inhabitants", type=int, default=30000)
    parser.add_argument("--weight", type=float, default=0.001, help="time between two arrivals, for the maps")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="queue-anarchy.png")
    args = parser.parse_args()

    x, y, built = city(args.inhabitants, args.seed)
    a = np.full(len(x), 1 / len(x))
    rates = SPARE * built
    way = np.linalg.norm(x[:, None] - y[None], axis=-1)
    names = "ABCDEFGH"

    closest = way.argmin(1)
    crowd = np.bincount(closest, minlength=len(y)) / len(x)
    print(
        "closest counter: way %.4f, loads over rates " % way.min(1).mean() + " ".join(f"{v:.0%}" for v in crowd / rates)
    )

    # The limit of a large city: the transport of everybody into the rates of the counters.
    start = time.perf_counter()
    limit = deblais.solve(x, y, a, rates, mass=1.0, p=1, options=deblais.Options(threads=args.threads))
    rent = float(-(rates * limit.g).sum())
    print(
        f"partial transport: way {limit.cost:.6f}, rent of the full counters {rent:.6f}, "
        f"price of anarchy of a large city {1 + rent / limit.cost:.4f}  ({time.perf_counter() - start:.2f} s)"
    )

    weights = sorted(set(np.logspace(-8, 0, 33).tolist() + [args.weight]))
    found = {name: [] for name in penalties()}
    for name, penalty in penalties().items():
        for weight in weights:
            start = time.perf_counter()
            plan = deblais.unbalanced.solve(
                x,
                y,
                a,
                built,
                deblais.Fixed(),
                deblais.Divergence(penalty, weight),
                p=1,
                options=deblais.Options(threads=args.threads),
            )
            seconds = time.perf_counter() - start
            if plan.status != "optimal":
                raise RuntimeError(f"{name} at {weight:g}: {plan.status}")
            found[name].append(read(plan, way, rates, weight, tolled=name == "optimum"))
            found[name][-1]["seconds"] = seconds
    print(
        "%9s  %-11s %8s %8s %8s  %7s  %8s  %s"
        % ("weight", "plan", "way", "queues", "total", "fullest", "regret", "seconds")
    )
    anarchy = []
    for k, weight in enumerate(weights):
        for name in found:
            f = found[name][k]
            print(
                "%9.2e  %-11s %8.5f %8.5f %8.5f  %6.1f%%  %8.1e  %.2f"
                % (
                    weight,
                    name,
                    f["travel"],
                    f["queue"],
                    f["travel"] + f["queue"],
                    100 * (f["load"] / rates).max(),
                    f["regret"],
                    f["seconds"],
                )
            )
        total = [found[name][k]["travel"] + found[name][k]["queue"] for name in ("equilibrium", "optimum")]
        anarchy.append(total[0] / total[1])
        print("%9s  price of anarchy %.4f" % ("", anarchy[-1]))
    at = weights.index(args.weight)
    best, selfish = found["optimum"][at], found["equilibrium"][at]
    print(
        "tolls that make the optimum an equilibrium, weight %g: " % args.weight
        + " ".join(f"{n}={t:.4f}" for n, t in zip(names, best["toll"]))
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    fig = plt.figure(figsize=(16, 10.2))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.2, wspace=0.27)

    # The maps: each inhabitant in the color of their counter.
    rng = np.random.default_rng(1)
    shown = rng.permutation(len(x))[:60000]
    tints = np.array([to_rgb(c) for c in COLORS])

    def counter_of(plan):
        # An inhabitant that the plan splits between two counters is drawn at the one that receives the most of them.
        most = np.zeros(len(x))
        where = np.zeros(len(x), dtype=int)
        for i, j, mass in zip(plan.source, plan.target, plan.mass):
            if mass > most[i]:
                most[i], where[i] = mass, j
        return where

    past = [names[j] for j in range(len(y)) if crowd[j] >= rates[j]]
    maps = [
        ("Closest counter" + (f": {', '.join(past)} past their rates" if past else ""), closest, crowd),
        ("Equilibrium: everyone at their least time", counter_of(selfish["plan"]), selfish["load"]),
        ("Optimum: the least total time", counter_of(best["plan"]), best["load"]),
    ]
    for k, (title, where, load) in enumerate(maps):
        ax = fig.add_subplot(grid[0, k])
        ax.scatter(*x[shown].T, s=1.6, color=tints[where[shown]], alpha=0.5, linewidths=0, rasterized=True)
        for j, (px, py) in enumerate(y):
            ax.scatter([px], [py], s=150, color=COLORS[j], edgecolors="white", linewidths=2, zorder=3)
            full = load[j] / rates[j]
            ax.annotate(
                f"{names[j]}  {full:.1%}" if abs(full - 1) < 0.05 else f"{names[j]}  {full:.0%}",
                (px, py),
                xytext=(0, 11),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                color="0.1",
                zorder=4,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            )
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("0.8")
    fig.text(
        0.125,
        0.455,
        "Each inhabitant in the color of their counter, the one that receives most of them if they are split; at each counter,"
        " what it receives over the rate of its service.",
        fontsize=9.5,
        color="0.35",
    )

    # What each counter receives, over its rate.
    bx = fig.add_subplot(grid[1, 0])
    order = np.arange(len(y))
    for j in order:
        bx.plot(
            [j, j], [selfish["load"][j] / rates[j], best["load"][j] / rates[j]], color="0.75", linewidth=2, zorder=1
        )
        bx.scatter(
            [j], [selfish["load"][j] / rates[j]], s=70, color=COLORS[j], edgecolors="white", linewidths=1.5, zorder=3
        )
        bx.scatter(
            [j], [best["load"][j] / rates[j]], s=70, facecolors="white", edgecolors=COLORS[j], linewidths=2, zorder=3
        )
    bx.axhline(1, color="0.4", linewidth=1, linestyle="--")
    bx.annotate(
        "rate of the service",
        (len(y) - 0.6, 1),
        xytext=(0, 4),
        textcoords="offset points",
        fontsize=9,
        color="0.35",
        ha="right",
    )
    bx.axhline(1 / SPARE, color="0.7", linewidth=1, linestyle=":")
    bx.annotate("built for", (-0.5, 1 / SPARE), xytext=(0, -11), textcoords="offset points", fontsize=9, color="0.35")
    bx.scatter([], [], s=70, color="0.35", edgecolors="white", linewidths=1.5, label="equilibrium")
    bx.scatter([], [], s=70, facecolors="white", edgecolors="0.35", linewidths=2, label="optimum")
    bx.legend(frameon=False, loc="lower left", fontsize=9.5)
    bx.set_xticks(order)
    bx.set_xticklabels(list(names[: len(y)]))
    bx.set_xlim(-0.6, len(y) - 0.4)
    bx.set_ylim(0.3, 1.06)
    bx.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    bx.set_ylabel("load of the counter, over its rate")
    bx.set_title("The optimum relieves the busiest counters")

    # The time of an inhabitant, on average: the way and the queue.
    cx = fig.add_subplot(grid[1, 1])
    rows = [("optimum", best), ("equilibrium", selfish)]
    for k, (name, f) in enumerate(rows):
        cx.barh(k, f["travel"], height=0.5, color="#257de0", edgecolor="white", linewidth=2)
        cx.barh(k, f["queue"], left=f["travel"], height=0.5, color="#f47230", edgecolor="white", linewidth=2)
        cx.annotate(f"{f['travel']:.4f}", (f["travel"] / 2, k), ha="center", va="center", fontsize=9.5, color="white")
        cx.annotate(
            f"{f['queue']:.4f}",
            (f["travel"] + f["queue"] / 2, k),
            ha="center",
            va="center",
            fontsize=9.5,
            color="white",
        )
        cx.annotate(
            f"{f['travel'] + f['queue']:.4f}",
            (f["travel"] + f["queue"], k),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
            color="0.1",
        )
    from matplotlib.patches import Patch

    cx.legend(
        handles=[Patch(color="#257de0", label="way"), Patch(color="#f47230", label="queue, service included")],
        frameon=False,
        loc="upper center",
        ncols=2,
        fontsize=9.5,
    )
    cx.set_yticks([0, 1])
    cx.set_yticklabels([name for name, _ in rows])
    cx.set_ylim(-0.6, 1.9)
    cx.set_xlim(0, 1.18 * (selfish["travel"] + selfish["queue"]))
    cx.set_xlabel("time of an inhabitant, on average")
    cx.set_title(f"The equilibrium takes {anarchy[at] - 1:.0%} longer: queues")

    # The price of anarchy against the weight, and its limit read on the partial transport.
    dx = fig.add_subplot(grid[1, 2])
    dx.axhline(1 + rent / limit.cost, color="0.4", linewidth=1, linestyle="--")
    dx.annotate(
        f"limit, read on the\npartial transport: {1 + rent / limit.cost:.3f}",
        (weights[0], 1 + rent / limit.cost),
        xytext=(0, -6),
        textcoords="offset points",
        fontsize=9,
        color="0.35",
        va="top",
    )
    dx.plot(weights, anarchy, color="#257de0", linewidth=2)
    dx.scatter([args.weight], [anarchy[at]], s=70, color="#257de0", edgecolors="white", linewidths=2, zorder=3)
    dx.annotate(
        "the maps", (args.weight, anarchy[at]), xytext=(8, 4), textcoords="offset points", fontsize=9, color="0.35"
    )
    dx.annotate(
        "larger city",
        (0.04, 0.05),
        xytext=(0.3, 0.05),
        xycoords="axes fraction",
        textcoords="axes fraction",
        fontsize=9,
        color="0.35",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "0.5"},
    )
    dx.set_xscale("log")
    dx.set_ylim(1, None)
    dx.set_xlabel("weight: time between two arrivals")
    dx.set_ylabel("total time, equilibrium over optimum")
    dx.set_title("The price of anarchy, and its limit in a large city")
    for ax in (bx, cx, dx):
        ax.grid(color="0.9", linewidth=0.6, axis="x" if ax is cx else "both")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(args.out, dpi=150, facecolor="white", bbox_inches="tight")
    print("written:", args.out)


if __name__ == "__main__":
    main()
