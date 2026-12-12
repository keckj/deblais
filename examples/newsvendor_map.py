# SPDX-License-Identifier: MIT OR Apache-2.0
"""Stocks under random demand: the newsvendor on a map.

Five warehouses hold a stock that they ship to the last unit. Every shop sells a random amount,
known by its mean a and its spread sigma: a unit left on the shelf costs h, a sale missed costs p.
With s units delivered, the shop expects to pay

    D(s | a) = h E[(s - d)+] + p E[(d - s)+]

which for a demand d that follows Student's law with two degrees of freedom is the pinball loss of
quantile regression, rounded by the spread:

    D(s | a) = (h + p) / 2 * (sqrt(sigma^2 + (s - a)^2) + (s - a)) - p * (s - a)

This is the penalty of the shops, given to deblais as a symox expression, while the warehouses are
a fixed side. It is no entropy: it is least above the mean, grows like a line on both sides, and
lets a shop go without any delivery. The exact plan has a law that the figure shows: the chance
that a shop runs out is the price of a unit at its door, over h + p.

    python examples/newsvendor_map.py --shops 20000 --threads 4 --out newsvendor-map.png
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

import deblais

H, P = 0.1, 1.0  # a unit left over, a sale missed: in units of the way across the map
SPREAD = 0.25  # the spread of the demand of a shop of mean size, over its mean
NAMES = "ABCDE"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, SOFT, GRID = "#1f2430", "#5b6472", "#d9dde3"


def country(shops: int, seed: int):
    """Shops gathered in towns, with their mean demands, and five warehouses near the largest towns."""
    rng = np.random.default_rng(seed)
    towns = rng.random((14, 2)) * 0.84 + 0.08
    size = rng.pareto(1.3, 14) + 0.3
    which = rng.choice(14, shops, p=size / size.sum())
    y = towns[which] + 0.055 * rng.standard_normal((shops, 2)) * (0.4 + rng.random((shops, 1)))
    y = np.clip(y, 0.005, 0.995)
    b = np.exp(0.6 * rng.standard_normal(shops))
    b /= b.sum()
    # Lloyd's steps from the largest towns put each warehouse in the middle of its customers.
    x = towns[np.argsort(-size)[:5]].copy()
    for _ in range(20):
        near = np.linalg.norm(y[:, None] - x[None], axis=-1).argmin(1)
        for i in range(5):
            if (near == i).any():
                x[i] = np.average(y[near == i], axis=0, weights=b[near == i])
    order = np.argsort(x[:, 0])
    return x[order], y, b


def spread(b: np.ndarray) -> np.ndarray:
    """The spread of the demand of each shop: like the square root of its mean, as for counts."""
    return SPREAD * np.sqrt(b * b.mean())


def penalty(shops: int):
    """The expected cost of a shop, in the symbols of deblais: r delivered, a its mean demand."""
    import symox

    r, a = deblais.penalty_symbols()
    sigma = SPREAD * symox.sqrt(a * symox.Float(1 / shops))
    return (H + P) / 2 * (symox.sqrt(sigma**2 + (r - a) ** 2) + (r - a)) - P * (r - a)


def read(plan, x, y, b):
    """What a plan gives: deliveries, chance of running out, costs, and how far it is from its law."""
    sigma = spread(b)
    s = np.bincount(plan.target, weights=plan.mass, minlength=len(b))
    z = (s - b) / sigma
    root = np.sqrt(1 + z * z)
    out = (1 - z / root) / 2  # the chance that the demand exceeds the delivery
    way = np.linalg.norm(x[plan.source] - y[plan.target], axis=1)
    house = np.full(len(b), -1)
    for k in np.argsort(plan.mass):  # the warehouse that sends a shop the most
        house[plan.target[k]] = plan.source[k]
    price = plan.g  # of a unit at the door of the shop: its worth at the warehouse, plus the way
    served = s > 0
    # The law, where a shop is served: its chance of running out is (h + price) / (h + p).
    law = np.abs(out - (H + price) / (H + P))[served].max()
    # A shop that is not served would pay more for a first unit than it saves.
    first = P - (H + P) * (1 - (b / sigma) / np.sqrt(1 + (b / sigma) ** 2)) / 2
    wait = (price - first)[~served].min() if (~served).any() else math.inf
    # The prices are feasible, and tight where a unit travels.
    reach = np.linalg.norm(x[:, None] - y[None], axis=-1) - plan.f[:, None]
    slack = (reach - plan.g[None]).min()
    tight = np.abs(way - plan.f[plan.source] - plan.g[plan.target]).max()
    return {
        "delivered": s,
        "out": out,
        "house": house,
        "served": served,
        "price": price,
        "way": float((plan.mass * way).sum()),
        "left": float((H * sigma / 2 * (root + z)).sum()),
        "missed": float((P * sigma / 2 * (root - z)).sum()),
        "law": float(law),
        "wait": float(wait),
        "slack": float(slack),
        "tight": float(tight),
        "distance": np.linalg.norm(x[np.maximum(house, 0)] - y, axis=1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shops", type=int, default=20000)
    parser.add_argument(
        "--margin", type=float, default=1.25, help="stock of a warehouse over the mean demand around it"
    )
    parser.add_argument("--lost", type=float, default=0.5, help="share of its stock that the largest warehouse loses")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--out", default="newsvendor-map.png")
    args = parser.parse_args()

    x, y, b = country(args.shops, args.seed)
    near = np.linalg.norm(y[:, None] - x[None], axis=-1).argmin(1)
    stock = args.margin * np.bincount(near, weights=b, minlength=len(x))
    cost = penalty(args.shops)
    hit = int(stock.argmax())  # the largest warehouse is the one that loses its stock

    def solve(lost: float):
        held = stock.copy()
        held[hit] *= 1 - lost
        start = time.perf_counter()
        plan = deblais.unbalanced.solve(
            x,
            y,
            held,
            b,
            deblais.Fixed(),
            deblais.Divergence(cost, 1.0),
            p=1,
            options=deblais.Options(potentials=True, threads=args.threads),
        )
        seconds = time.perf_counter() - start
        if plan.status != "optimal":
            raise SystemExit(f"the solve ended {plan.status} with {lost:.0%} lost")
        facts = read(plan, x, y, b)
        facts.update(plan=plan, seconds=seconds, lost=lost, stock=held)
        return facts

    print(f"{args.shops} shops, {len(x)} warehouses, stock {stock.sum():.3f} for a mean demand of 1")
    print("stock of the warehouses " + " ".join(f"{NAMES[i]}={v:.3f}" for i, v in enumerate(stock)))
    whole, burnt = solve(0.0), solve(args.lost)
    for name, facts in (("whole stock", whole), (f"{NAMES[hit]} loses {args.lost:.0%}", burnt)):
        total = facts["way"] + facts["left"] + facts["missed"]
        print(
            f"{name}: way {facts['way']:.5f} left over {facts['left']:.5f} missed {facts['missed']:.5f} total {total:.5f} "
            f"(plan {facts['plan'].cost:.5f}) in {facts['seconds']:.2f}s"
        )
        print("  price at the warehouses " + " ".join(f"{NAMES[i]}={-v:.4f}" for i, v in enumerate(facts["plan"].f)))
        print(
            f"  shops not served {(~facts['served']).sum()}, mean chance of running out "
            f"{(b * facts['out']).sum():.3f}, by warehouse "
            + " ".join(
                f"{NAMES[i]}={np.average(facts['out'][facts['house'] == i], weights=b[facts['house'] == i]):.3f}"
                for i in range(len(x))
                if (facts["house"] == i).any()
            )
        )
        print(
            f"  law off by {facts['law']:.1e}, prices feasible to {min(facts['slack'], 0):.1e}, tight to {facts['tight']:.1e}, "
            f"a shop not served would lose at least {facts['wait']:.1e} on a first unit"
        )

    sweep = np.linspace(0, 1, 21)
    rows = [solve(float(lost)) for lost in sweep]
    seconds = [row["seconds"] for row in rows]
    print(
        f"{len(rows)} solves of the sweep, {min(seconds):.2f} to {max(seconds):.2f}s each; law off by "
        f"{max(row['law'] for row in rows):.1e} at most"
    )
    for row in rows[::4]:
        print(
            f"  lost {row['lost']:.0%}: prices "
            + " ".join(f"{-v:.4f}" for v in row["plan"].f)
            + f"  not served {(~row['served']).sum()}  total {row['way'] + row['left'] + row['missed']:.5f}"
        )

    draw(args, x, y, b, whole, burnt, rows, hit)


def draw(args, x, y, b, whole, burnt, rows, hit) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": SOFT,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    blues = LinearSegmentedColormap.from_list("out", ["#cfe2f8", "#8ab8ee", "#257de0", "#123f78", "#0a1f3d"])
    fig = plt.figure(figsize=(15.5, 9.6))
    grid = fig.add_gridspec(
        2, 3, height_ratios=[1.25, 1], hspace=0.3, wspace=0.24, left=0.045, right=0.985, top=0.93, bottom=0.07
    )
    rng = np.random.default_rng(0)
    shown = rng.permutation(len(b))[: min(len(b), 20000)]
    size = 2.5 + 22 * b[shown] / b.max()

    def chart(ax, facts, title):
        served = facts["served"][shown]
        ax.scatter(
            *y[shown][~served].T, s=size[~served], facecolor="none", edgecolor="#ec4647", linewidth=0.6, zorder=2
        )
        dots = ax.scatter(
            *y[shown][served].T,
            s=size[served],
            c=facts["out"][shown][served],
            cmap=blues,
            vmin=0,
            vmax=0.9,
            linewidth=0,
            zorder=3,
        )
        for i, at in enumerate(x):
            full = facts["stock"][i] / whole["stock"][i]
            ax.scatter(*at, s=260, marker="s", color="white", edgecolor=INK, linewidth=1.4, zorder=5)
            ax.scatter(*at, s=260 * full, marker="s", color=COLORS[i], linewidth=0, zorder=6)
            ax.annotate(
                NAMES[i],
                at,
                xytext=(0, 13),
                textcoords="offset points",
                ha="center",
                fontsize=12,
                weight="bold",
                zorder=7,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8),
            )
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal")
        ax.set_xticks([]), ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True), side.set_color(GRID)
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold")
        return dots

    left, middle = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    chart(left, whole, "Every warehouse has its stock")
    dots = chart(middle, burnt, f"{NAMES[hit]} has lost {args.lost:.0%} of its stock")
    missing = int((~burnt["served"]).sum())
    if missing:
        middle.scatter(
            [], [], s=18, facecolor="none", edgecolor="#ec4647", linewidth=0.8, label=f"{missing} shops get nothing"
        )
        middle.legend(loc="lower left", frameon=False, fontsize=9.5, handletextpad=0.2)
    bar = fig.colorbar(dots, ax=[left, middle], orientation="horizontal", fraction=0.035, pad=0.03, aspect=50)
    bar.set_label("chance that the shop runs out of stock")
    bar.outline.set_visible(False)
    bar.ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")

    # The law: the chance of running out against the way from the warehouse.
    law = fig.add_subplot(grid[0, 2])
    served = burnt["served"]
    far = burnt["distance"][served].max()
    for i in range(len(x)):
        mine = served & (burnt["house"] == i)
        if not mine.any():
            continue
        law.scatter(
            burnt["distance"][mine],
            burnt["out"][mine],
            s=5,
            color=COLORS[i],
            linewidth=0,
            alpha=0.5,
            zorder=3,
            label=f"{NAMES[i]}, a unit there is worth {-burnt['plan'].f[i]:.3f}",
        )
    law.set_xlim(0, far * 1.05), law.set_ylim(0, None)
    law.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    law.set_xlabel("way from the warehouse that serves the shop")
    law.set_ylabel("chance of running out = (h + worth + way) / (h + p)")
    law.grid(color=GRID, linewidth=0.6), law.set_axisbelow(True)
    key = law.legend(loc="lower right", frameon=False, fontsize=9, markerscale=3, handletextpad=0.1)
    for handle in key.legend_handles:
        handle.set_alpha(1)
    law.set_title("After the loss, a line for each warehouse", loc="left", fontsize=11.5, weight="bold")

    # The sweep: what a unit is worth at each warehouse as the largest one loses its stock.
    lost = np.array([row["lost"] for row in rows])
    price = fig.add_subplot(grid[1, 0:2])
    worth = np.array([-row["plan"].f for row in rows])
    for i in range(len(x)):
        price.plot(lost, worth[:, i], color=COLORS[i], linewidth=2, marker="o", markersize=3.5, label=NAMES[i])
    # The names at the end of the lines, moved apart where the lines end together.
    gap, at = 0.045 * (worth.max() - worth.min()), {}
    for i in np.argsort(worth[-1]):
        at[i] = max(worth[-1, i], max(at.values()) + gap) if at else worth[-1, i]
    for i, height in at.items():
        price.annotate(
            NAMES[i],
            (lost[-1], height),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=11,
            weight="bold",
        )
    price.axvline(args.lost, color=SOFT, linewidth=0.8, linestyle=(0, (3, 3)))
    price.annotate(
        "the map above",
        (args.lost, price.get_ylim()[1]),
        xytext=(-5, -4),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=9.5,
        color=SOFT,
    )
    price.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    price.set_xlabel(f"share of its stock that {NAMES[hit]} has lost")
    price.set_ylabel("worth of one more unit at the warehouse")
    price.grid(color=GRID, linewidth=0.6), price.set_axisbelow(True)
    price.legend(loc="upper left", frameon=False, ncol=5, fontsize=9.5, handlelength=1.2, columnspacing=1.2)
    price.set_title(
        "The loss of one warehouse raises the price of a unit at all of them", loc="left", fontsize=11.5, weight="bold"
    )

    # The bill: way, units left over, sales missed.
    bill = fig.add_subplot(grid[1, 2])
    parts = [
        ("way", "way to the shops", "#257de0"),
        ("left", "cost of the units left over", "#f47230"),
        ("missed", "cost of the sales missed", "#00b894"),
    ]
    base = np.zeros(len(rows))
    for key, label, color in parts:
        value = np.array([row[key] for row in rows])
        bill.fill_between(lost, base, base + value, color=color, linewidth=0, alpha=0.9, label=label)
        bill.plot(lost, base + value, color="white", linewidth=1.5)
        base = base + value
    bill.set_xlim(0, 1), bill.set_ylim(0, 1.3 * base.max())
    bill.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    bill.set_xlabel(f"share of its stock that {NAMES[hit]} has lost")
    bill.set_ylabel("expected cost")
    bill.legend(loc="upper left", frameon=False, fontsize=9.5, reverse=True)
    bill.set_title("The bill", loc="left", fontsize=11.5, weight="bold")

    fig.savefig(args.out, dpi=130, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
