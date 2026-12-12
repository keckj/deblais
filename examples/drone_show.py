#!/usr/bin/env python3
"""A drone light show choreographed by exact optimal transport.

Each change of figure is the optimal assignment, for the squared distance, of
the drones to the points of the next figure; every drone then flies in a
straight line at constant speed. Requires numpy, Pillow and deblais.

Why the drones never collide: the optimal assignment is cyclically monotone,
so for two drones <x_i - x_j, y_i - y_j> >= 0, and at every time t

    |p_i(t) - p_j(t)|^2 = (1-t)^2 |x_i - x_j|^2 + t^2 |y_i - y_j|^2
                          + 2 t (1-t) <x_i - x_j, y_i - y_j>
                       >= ((1-t)^2 + t^2) D^2 >= D^2 / 2.

If every figure keeps its drones at least D apart, they stay at least
D / sqrt(2) apart during every transition. The script also measures it.

    python examples/drone_show.py            # 10,000 drones
    python examples/drone_show.py --n 4000   # quicker
"""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import deblais

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/demo/drone-show"
FONT = ROOT / "docs/demo/paris-london/fonts/InstrumentSerif.ttf"
SPACING = 3.0  # minimum distance between two drones in a figure, metres
SPEED = 8.0  # top speed of the fastest drone, m/s
HOLD = 8.0  # seconds the show rests on each figure


def min_distance(p, chunk=2048):
    """Exact smallest distance between two of the points (brute force)."""
    best = np.inf
    q = np.ascontiguousarray(p, dtype=np.float64)
    sq = np.einsum("ij,ij->i", q, q)
    for start in range(0, len(q), chunk):
        a = q[start : start + chunk]
        d = sq[start : start + chunk, None] + sq[None, :] - 2 * a @ q.T
        d[np.arange(len(a)), start + np.arange(len(a))] = np.inf
        best = min(best, d.min())
    return float(np.sqrt(max(best, 0)))


def spread(points, center):
    """Scale a figure about its centre so that its closest drones are SPACING apart."""
    p = points - points.mean(0)
    return p * (SPACING / min_distance(p)) + center


def take(points, n, keep):
    """Keep n points: those with the smallest `keep` score."""
    assert len(points) >= n, (len(points), n)
    return points[np.argsort(keep, kind="stable")[:n]]


def lattice(n_side):
    g = np.arange(-n_side, n_side + 1)
    a, b, c = np.meshgrid(g, g, g, indexing="ij")
    p = np.column_stack((a.ravel(), b.ravel(), c.ravel()))
    return p[(p.sum(1) % 2) == 0].astype(float) / np.sqrt(2)  # FCC, nearest neighbours 1 apart


def hsv(h, s, v):
    h = (h % 1) * 6
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    table = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = np.zeros((len(h), 3))
    for k, (r, g, b) in enumerate(table):
        m = i == k
        out[m] = np.column_stack(
            (np.broadcast_to(r, h.shape)[m], np.broadcast_to(g, h.shape)[m], np.broadcast_to(b, h.shape)[m])
        )
    return out


def figures(n, rng):
    """Yield (name, subtitle, positions (n, 3), colours (n, 3) in [0, 1]); y is up, metres."""
    side = int(np.ceil(np.sqrt(n)))
    g = (np.arange(side) - (side - 1) / 2) * SPACING
    gx, gz = np.meshgrid(g, g, indexing="ij")
    pad = np.column_stack((gx.ravel(), np.zeros(side * side), gz.ravel()))[:n]
    yield "Launch", "THE DRONES WAIT ON THE FIELD", pad, np.tile([0.32, 0.10, 0.06], (n, 1))

    # Globe: a Fibonacci sphere.
    k = np.arange(n) + 0.5
    lat = np.arcsin(1 - 2 * k / n)
    lon = np.pi * (1 + 5**0.5) * k
    unit = np.column_stack((np.cos(lat) * np.cos(lon), np.sin(lat), np.cos(lat) * np.sin(lon)))
    sphere = spread(unit, [0, 0, 0])
    sphere += [0, 45 - sphere[:, 1].min(), 0]
    up = (unit[:, 1] + 1) / 2
    yield "Globe", "A SPHERE OF LIGHT", sphere, np.column_stack((0.15 + 0.85 * up**2, 0.45 + 0.45 * up, np.ones(n)))

    # Ring: a torus tilted towards the audience, rainbow along its length.
    ratio = 3.2
    nv = int(round(np.sqrt(n / ratio)))
    nu = int(np.ceil(n / nv))
    u, v = np.meshgrid(np.arange(nu) / nu * 2 * np.pi, np.arange(nv) / nv * 2 * np.pi, indexing="ij")
    u, v = u.ravel()[:n], (v + u / nu * np.pi).ravel()[:n]
    R, r = ratio, 1.0
    torus = np.column_stack(((R + r * np.cos(v)) * np.cos(u), r * np.sin(v), (R + r * np.cos(v)) * np.sin(u)))
    tilt = np.deg2rad(62)
    torus = torus @ np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]]).T
    torus = spread(torus, [0, 0, 0])
    torus += [0, 45 - torus[:, 1].min(), 0]
    yield "Ring", "A TORUS IN EVERY COLOUR", torus, hsv(u / (2 * np.pi), 0.85, 1.0)

    # Swell: a square sheet with standing waves.
    wave = pad.copy()
    a = wave[:, 0] / np.ptp(g) * 2 * np.pi, wave[:, 2] / np.ptp(g) * 2 * np.pi
    wave[:, 1] = 26 * np.sin(1.5 * a[0]) * np.cos(1.5 * a[1])
    wave = wave @ np.array([[1, 0, 0], [0, np.cos(0.45), -np.sin(0.45)], [0, np.sin(0.45), np.cos(0.45)]]).T
    wave += [0, 60 - wave[:, 1].min(), 0]
    h = (wave[:, 1] - wave[:, 1].min()) / np.ptp(wave[:, 1])
    yield "Swell", "A SHEET OF WAVES", wave, np.column_stack((0.25 + 0.75 * h, 0.85 - 0.55 * h, 1 - 0.1 * h))

    # Word: the name of the library in three layers, on a SPACING grid.
    layers = 3
    for size in range(60, 2000, 4):
        font = ImageFont.truetype(str(FONT), size)
        box = font.getbbox("deblais")
        im = Image.new("L", (box[2] + 8, box[3] + 8))
        ImageDraw.Draw(im).text((4, 4), "deblais", font=font, fill=255)
        mask = np.asarray(im) > 127
        if mask.sum() * layers >= n:
            break
    rows, cols = np.nonzero(mask)
    plane = np.column_stack((cols - cols.mean(), rows.max() - rows)).astype(float) * SPACING
    word = np.concatenate([np.column_stack((plane, np.full(len(plane), (k - 1) * SPACING))) for k in range(layers)])
    word = take(word, n, rng.random(len(word)))
    word += [0, 50 - word[:, 1].min(), 0]
    lift = (word[:, 1] - word[:, 1].min()) / np.ptp(word[:, 1])
    across = (word[:, 0] - word[:, 0].min()) / np.ptp(word[:, 0])
    cyan, violet, pink = np.array([0.45, 0.95, 1.0]), np.array([0.72, 0.6, 1.0]), np.array([1.0, 0.4, 0.85])
    w = across[:, None]
    tint = np.where(w < 0.5, cyan + (violet - cyan) * 2 * w, violet + (pink - violet) * (2 * w - 1))
    yield "Word", "THE NAME OF THE SOLVER", word, 0.25 + 0.75 * tint * (0.8 + 0.2 * lift[:, None])

    # Therefore: three solid balls in a triangle, the mark of deblais.
    centers = np.array([[0, 1, 0], [-np.sin(np.pi / 3), -0.5, 0], [np.sin(np.pi / 3), -0.5, 0]])
    m = lattice(40)
    for radius in np.arange(4, 40, 0.25):
        ball = m[np.linalg.norm(m, axis=1) <= radius]
        if 3 * len(ball) >= n:
            break
    gap = 2 * radius * 1.45
    balls = np.concatenate([ball + c * gap for c in centers])
    depth = np.concatenate([np.linalg.norm(ball, axis=1)] * 3)
    which = np.repeat(np.arange(3), len(ball))
    keep = np.argsort(depth + 1e-6 * rng.random(len(depth)), kind="stable")[:n]  # drop the outer shell
    balls = balls[keep] * SPACING
    balls += [0, 50 - balls[:, 1].min(), 0]
    core = (depth[keep] / depth[keep].max())[:, None]
    hue = np.array([[1.0, 0.78, 0.45], [0.45, 0.95, 1.0], [1.0, 0.42, 0.86]])[which[keep]]
    yield "Therefore", "THREE DOTS, THE MARK OF DEBLAIS", balls, hue * (1 - 0.35 * core) + 0.35 * core

    yield "Landing", "EVERY DRONE BACK ON THE FIELD", pad, np.tile([0.32, 0.10, 0.06], (n, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(20261202)
    n = args.n
    OUT.mkdir(parents=True, exist_ok=True)

    scenes = list(figures(n, rng))
    # Positions of drone i in every figure, and its colour there.
    path = [scenes[0][2]]
    colours = [scenes[0][3]]
    meta = {
        "n": n,
        "spacing": SPACING,
        "speed": SPEED,
        "hold": HOLD,
        "deblais": deblais.__version__,
        "figures": [],
        "transitions": [],
    }
    for k, (name, subtitle, points, colour) in enumerate(scenes):
        spacing = min_distance(points)
        assert spacing >= SPACING * (1 - 1e-9), (name, spacing)
        meta["figures"].append(
            {"name": name, "subtitle": subtitle, "spacing": spacing, "size": np.ptp(points, axis=0).tolist()}
        )
        print(
            f"{name:>10}: {n:,} drones, closest {spacing:.2f} m, extent {np.ptp(points, axis=0).round(0)} m", flush=True
        )
        if k == 0:
            continue
        x = path[-1]
        start = time.perf_counter()
        plan = deblais.solve(x, points, options=deblais.Options(threads=args.threads))
        seconds = time.perf_counter() - start
        assert plan.status == "optimal", plan.status
        sigma = np.asarray(plan.assignment())
        assert np.array_equal(np.sort(sigma), np.arange(n))
        y = points[sigma]
        path.append(y)
        colours.append(colour[sigma])
        d = np.linalg.norm(y - x, axis=1)
        # Measured separation along the flight, on a fine grid of times.
        times = np.linspace(0, 1, 41)
        separation = [min_distance((1 - t) * x + t * y) for t in times]
        # All drones share a smoothstep timing, whose top speed is 1.5 times the mean.
        duration = 1.5 * d.max() / SPEED
        meta["transitions"].append(
            {
                "from": scenes[k - 1][0],
                "to": name,
                "status": plan.status,
                "cost": float(np.mean(d**2)),
                "solve_seconds": seconds,
                "mean_distance": float(d.mean()),
                "max_distance": float(d.max()),
                "duration": duration,
                "separation": separation,
            }
        )
        print(
            f'{"":>10}  solved in {seconds:.2f} s, longest flight {d.max():.0f} m ({duration:.0f} s at {SPEED:g} m/s), '
            f"closest in flight {min(separation):.2f} m (bound {SPACING / np.sqrt(2):.2f} m)",
            flush=True,
        )
        assert min(separation) >= SPACING / np.sqrt(2) * (1 - 1e-9)

    raw = (
        np.stack(path).astype("<f4").tobytes() + np.round(np.clip(np.stack(colours), 0, 1) * 255).astype("u1").tobytes()
    )
    (OUT / "show.bin.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    meta["data_sha256"] = hashlib.sha256(raw).hexdigest()
    meta["layout"] = "float32 xyz of every drone in every figure, then uint8 rgb of every drone in every figure"
    (OUT / "show.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f'wrote {OUT / "show.bin.gz"} ({len(raw) / 1e6:.1f} MB raw)')


if __name__ == "__main__":
    main()
