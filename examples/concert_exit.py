# SPDX-License-Identifier: MIT OR Apache-2.0
"""Leaving the concert: a crowd, a few stops, and seats for six people in seven.

The lights come on over 14,000 people in an arena. Around it, seventeen stops
(metro, tram, bus, rail, ferry, car parks) hold 12,000 seats between them.
Nobody has to ride: a person may walk home, and a stop may leave with empty
seats. This is unbalanced optimal transport between two point clouds, the
people (mass 1 each) and the stops (mass = seats), for the squared distance in
km^2 and a penalty on what each side keeps:

    min  sum_ij P_ij |x_i - y_j|^2 + sum_i D(r_i | 1) + sum_j D(c_j | seats_j)

with r the riders leaving each person and c the load of each stop. The script
solves it for three penalties and eight weights each:

    TV   deblais.TV(w)   a person rides when the walk costs less than 2 w,
                         whole; no stop takes more riders than it has seats
    KL   deblais.KL(w)   everybody leaves a little, in proportion; a stop in
                         demand runs over by a percentage
    L2   deblais.L2(w) on the people, deblais.L2(w / 2400) on the stops: the
                         quadratic penalty counts heads, so the weight of a
                         stop is that of a person divided by the seats of the
                         largest stop; a stop runs over by a number of riders

It checks every plan against the optimality conditions of its penalty and
writes the data of the interactive page docs/demo/concert-exit/.
Requires numpy and deblais.

    python examples/concert_exit.py                  # 14,000 people
    python examples/concert_exit.py --people 4000    # quicker
"""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import deblais

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/demo/concert-exit"

# The arena is a rounded rectangle centred at the origin, the stage on its west side. Lengths in km.
ARENA = {"half_width": 0.5, "half_height": 0.38, "radius": 0.12, "stage": [-0.44, 0.0]}
EXTENT = [-1.36, -0.94, 1.34, 0.86]
WEIGHTS = (0.03, 0.06, 0.12, 0.25, 0.5, 1.0, 2.0, 4.0)
# name, kind, x, y, seats for 14,000 people.
STOPS = (
    ("Arena North", "metro", 0.72, 0.52, 2400),
    ("Riverside", "metro", -0.95, -0.42, 2000),
    ("Central", "rail", 1.12, -0.55, 1400),
    ("Gardens", "tram", -0.20, 0.60, 800),
    ("Museum", "tram", 0.35, 0.68, 800),
    ("East Gate", "tram", 0.85, -0.05, 600),
    ("Old Mill", "tram", -0.60, 0.62, 600),
    ("Market", "bus", 0.68, 0.20, 300),
    ("South Gate", "bus", 0.10, -0.52, 300),
    ("Canal", "bus", -0.45, -0.56, 250),
    ("Depot", "bus", 0.55, -0.48, 250),
    ("Backstage", "bus", -0.72, 0.12, 200),
    ("Hillside", "bus", -1.08, 0.35, 200),
    ("North-East", "car park", 1.10, 0.62, 700),
    ("South", "car park", -0.10, -0.72, 500),
    ("West", "car park", -1.15, -0.05, 400),
    ("Pier", "ferry", -0.62, -0.74, 300),
)
HUES = 8


def in_arena(p):
    """Whether the points lie in the rounded rectangle of the arena."""
    q = np.abs(p) - [ARENA["half_width"] - ARENA["radius"], ARENA["half_height"] - ARENA["radius"]]
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) <= ARENA["radius"]


def crowd(n, rng):
    """n people in the arena: a fan in front of the stage, two bars, and the rest anywhere."""

    def draw(k, sample):
        out = np.empty((0, 2))
        while len(out) < k:
            p = sample(2 * k + 16)
            out = np.concatenate([out, p[in_arena(p)]])
        return out[:k]

    def pit(k):
        angle = (rng.random(k) - 0.5) * 2.4
        radius = 0.04 + 0.42 * rng.random(k) ** 0.8
        return ARENA["stage"] + np.c_[radius * np.cos(angle), radius * np.sin(angle)]

    k_pit, k_bar = int(0.45 * n), int(0.15 * n)
    return np.concatenate(
        [
            draw(k_pit, pit),
            draw(k_bar, lambda k: rng.normal(size=(k, 2)) * 0.08 + [0.30, 0.20]),
            draw(k_bar, lambda k: rng.normal(size=(k, 2)) * [0.16, 0.05] + [0.12, -0.27]),
            draw(
                n - k_pit - 2 * k_bar,
                lambda k: (rng.random((k, 2)) - 0.5) * [2 * ARENA["half_width"], 2 * ARENA["half_height"]],
            ),
        ]
    )


def hues(y, seats):
    """One of HUES colours per stop, the stops of a colour as far apart as can be."""
    hue = np.full(len(y), -1)
    for j in np.argsort(-seats, kind="stable"):
        gap = [
            min((np.linalg.norm(y[j] - y[k]) for k in np.flatnonzero(hue == h)), default=np.inf) for h in range(HUES)
        ]
        hue[j] = int(np.argmax(gap))
    return hue


def check(name, w, plan, x, y, a, b, r, c, weight_stops):
    """The optimality conditions of the penalty: what each side keeps, from its potential."""
    f, g = np.asarray(plan.f), np.asarray(plan.g)
    cost = np.sum((x[plan.source] - y[plan.target]) ** 2, axis=1)
    assert np.allclose(
        f[plan.source] + g[plan.target], cost, atol=1e-7
    ), "the potentials do not add up to the cost on the plan"
    if name == "TV":
        # A unit moves only when its cost is below the two weights together, and no side exceeds its mass.
        assert np.all(cost <= 2 * w + 1e-9) and r.max() <= 1 + 1e-9 and np.all(c <= b + 1e-6)
    elif name == "KL":
        assert np.allclose(r, a * np.exp(-f / w), atol=1e-6) and np.allclose(
            c, b * np.exp(-g / w), rtol=1e-6, atol=1e-4
        )
    else:
        assert np.allclose(r, np.maximum(a - f / w, 0), atol=1e-6)
        assert np.allclose(c, np.maximum(b - g / weight_stops, 0), rtol=1e-6, atol=1e-4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--people", type=int, default=14_000)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--out", type=Path, default=OUT, help="folder of the data of the page")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    n, m = args.people, len(STOPS)
    options = deblais.Options(threads=args.threads)

    x = crowd(n, rng)
    y = np.array([s[2:4] for s in STOPS], dtype=float)
    a = np.ones(n)
    b = np.round(np.array([s[4] for s in STOPS]) * n / 14_000)
    reference = b.max()
    print(f"{n:,} people, {m} stops, {b.sum():,.0f} seats", flush=True)

    # Positions on 16 bits over the extent of the map: 4 cm.
    lo, hi = np.array(EXTENT[:2]), np.array(EXTENT[2:])
    chunks = [np.round((x - lo) / (hi - lo) * 65535).astype("<u2").tobytes()]
    scenarios = []
    print(
        f'{"":8}{"weight":>7}{"seconds":>9}{"riders":>9}{"walk home":>11}{"empty seats":>13}{"over capacity":>15}{"fullest":>9}'
    )
    for name in ("TV", "KL", "L2"):
        for w in WEIGHTS:
            if name == "L2":
                people, stops = deblais.L2(w), deblais.L2(w / reference)
            else:
                people, stops = getattr(deblais, name)(w), None
            start = time.perf_counter()
            plan = deblais.unbalanced.solve(x, y, a, b, people, stops, options=options)
            seconds = time.perf_counter() - start
            assert plan.status == "optimal", (name, w, plan.status)
            source, target, mass = np.asarray(plan.source), np.asarray(plan.target), np.asarray(plan.mass)
            r = np.bincount(source, mass, n)
            c = np.bincount(target, mass, m)
            check(name, w, plan, x, y, a, b, r, c, w / reference)
            shipped = float(mass.sum())
            assert abs(shipped - plan.transported_mass) <= 1e-6 * max(shipped, 1)
            # A person rides for at most one: what they ship beyond their own mass is counted apart.
            riders = float(np.minimum(r, a).sum())
            walk_home = float(np.maximum(a - r, 0).sum())

            # One byte per edge for its stop, one for the share of the person that rides there.
            share = np.round(np.minimum(mass, 1) * 255).astype(int)
            keep = share > 0
            order = np.argsort(source[keep], kind="stable")
            count = np.bincount(source[keep], minlength=n)
            assert count.max() < 256
            chunks += [
                count.astype("u1").tobytes(),
                target[keep][order].astype("u1").tobytes(),
                share[keep][order].astype("u1").tobytes(),
            ]
            scenarios.append(
                {
                    "penalty": name,
                    "weight": w,
                    "status": plan.status,
                    "solve_seconds": round(seconds, 3),
                    "cost": float(plan.cost),
                    "edges": int(keep.sum()),
                    "riders": round(riders, 1),
                    "walk_home": round(walk_home, 1),
                    "empty_seats": round(float(np.maximum(b - c, 0).sum()), 1),
                    "over_capacity": round(float(np.maximum(c - b, 0).sum()), 1),
                    # Mass that a person ships beyond herself: nothing under TV, a little under KL and L2.
                    "beyond_one": round(float(np.maximum(r - a, 0).sum()), 1),
                    "loads": np.round(c, 1).tolist(),
                }
            )
            print(
                f"{name:8}{w:7g}{seconds:9.2f}{riders:9.0f}{walk_home:11.0f}{np.maximum(b - c, 0).sum():13.0f}"
                f"{np.maximum(c - b, 0).sum():15.0f}{(c / b).max():8.0%}",
                flush=True,
            )

    raw = b"".join(chunks)
    hue = hues(y, b)
    meta = {
        "people": n,
        "seats": float(b.sum()),
        "extent": EXTENT,
        "arena": ARENA,
        "reference_seats": float(reference),
        "deblais": deblais.__version__,
        "seed": args.seed,
        "weights": list(WEIGHTS),
        "stops": [
            {"name": s[0], "kind": s[1], "x": s[2], "y": s[3], "seats": float(b[j]), "hue": int(hue[j])}
            for j, s in enumerate(STOPS)
        ],
        "scenarios": scenarios,
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "layout": "uint16 xy of every person over the extent (little endian); then for every scenario, in order: "
        "uint8 number of edges of every person, uint8 stop of every edge, uint8 share of the person "
        "on every edge (255 = the whole person), the edges grouped by person",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "concert.bin.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    (args.out / "concert.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f'wrote {args.out / "concert.bin.gz"} ({len(raw) / 1e6:.2f} MB raw)')


if __name__ == "__main__":
    main()
