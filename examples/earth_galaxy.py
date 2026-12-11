#!/usr/bin/env python3
"""One million 3D particles: Earth night lights on a sphere -> synthetic spiral.

Run prepare, the pinned v1.2.1 C++ solver, then pack. Requires numpy, Pillow.
The galaxy is procedural, not an observed 3D reconstruction of Andromeda.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".cache/earth-galaxy-1m"
OUT = ROOT / "docs/demo/earth-galaxy"
URL = "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/imagerecords/144000/144898/BlackMarble_2016_3km.jpg"


def prepare(n):
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261202)
    source = ROOT / ".cache/earth-andromeda-1m/earth.jpg"
    if not source.exists():
        source = WORK / "earth.jpg"
        if not source.exists():
            urllib.request.urlretrieve(URL, source)
    Image.MAX_IMAGE_PIXELS = 120_000_000
    im = Image.open(source).convert("RGB")
    im.thumbnail((6750, 6750), Image.Resampling.LANCZOS)
    rgb = np.asarray(im, dtype="f8") / 255
    h, w, _ = rgb.shape
    # Include the spherical area Jacobian: equal angular pixels have unequal area.
    latitude = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    weights = np.maximum(rgb[..., 0] - 0.9 * rgb[..., 2] - 0.015, 0) * np.cos(latitude[:, None])
    cdf = np.cumsum(weights.ravel())
    pixels = np.searchsorted(cdf, (np.arange(n) + rng.random(n)) / n * cdf[-1])
    rng.shuffle(pixels)
    rows, cols = np.divmod(pixels, w)
    lon = ((cols + rng.random(n)) / w - 0.5) * 2 * np.pi
    lat = (0.5 - (rows + rng.random(n)) / h) * np.pi
    earth = 0.34 * np.column_stack((np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)))
    earth_rgb = rgb[rows, cols].copy()
    earth_rgb /= np.maximum(earth_rgb.max(axis=1, keepdims=True), 1e-8)
    # An explicitly artistic warm display palette, derived from city-light chromaticity.
    earth_rgb *= np.array([1.0, 0.84, 0.56])

    # Truncated exponential disk: radial density r exp(-r/R), four spiral arms.
    radial_grid = np.linspace(0.001, 0.56, 16384)
    radial_cdf = np.cumsum(radial_grid * np.exp(-radial_grid / 0.13))
    r = np.interp(rng.random(n) * radial_cdf[-1], radial_cdf, radial_grid)
    arm = rng.integers(0, 4, n)
    theta = arm * np.pi / 2 + 3.8 * np.log1p(r / 0.045) + rng.normal(0, 0.13, n)
    diffuse = rng.random(n) < 0.23
    theta[diffuse] = rng.uniform(0, 2 * np.pi, diffuse.sum())
    z = rng.normal(0, 0.005 + 0.016 * np.exp(-r / 0.13), n)
    galaxy = np.column_stack((r * np.cos(theta), r * np.sin(theta), z))
    bulge = rng.random(n) < 0.12
    galaxy[bulge] = rng.normal(size=(bulge.sum(), 3)) * [0.042, 0.042, 0.027]
    cold = np.clip(r / 0.40, 0, 1)[:, None] ** 0.7
    galaxy_rgb = (1 - cold) * [1.0, 0.72, 0.34] + cold * [0.32, 0.62, 1.0]
    galaxy_rgb[diffuse] = 0.65 * galaxy_rgb[diffuse] + 0.35
    galaxy_rgb[bulge] = [1.0, 0.78, 0.48]
    # A rigid tilt preserves the intended 3D morphology.
    tilt, turn = np.deg2rad(28), np.deg2rad(-15)
    rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    rz = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    galaxy = galaxy @ rx.T @ rz.T
    for name, points, colors in [("earth", earth, earth_rgb), ("galaxy", galaxy, galaxy_rgb)]:
        points.astype("<f8").tofile(WORK / f"{name}.f64")
        np.round(np.clip(colors, 0, 1) * 255).astype("u1").tofile(WORK / f"{name}.rgb")
        print(f"{name}: {n:,} points, XYZ bounds {points.min(0)} to {points.max(0)}", flush=True)
    meta = {
        "n": n,
        "seed": 20261202,
        "dimension": 3,
        "version": "1.2.1",
        "status": "computing",
        "source_url": URL,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_model": "Warm night-light intensity on a radius-0.34 sphere; cos(latitude) area weighting.",
        "target_model": "Synthetic four-arm spiral, exponential disk, nonzero Gaussian thickness and 3D bulge.",
        "colour_model": "Artistic warm Earth palette and gold/blue radial galaxy palette; colours do not enter the transport cost.",
    }
    (WORK / "sampling.json").write_text(json.dumps(meta, indent=2) + "\n")


def pack():
    stats = json.loads((WORK / "plan.json").read_text())
    n = stats["n"]
    x = np.fromfile(WORK / "earth.f64", "<f8").reshape(n, 3)
    y = np.fromfile(WORK / "galaxy.f64", "<f8").reshape(n, 3)
    sigma = np.fromfile(WORK / "plan.assignment.i32", "<i4")
    assert len(sigma) == n and np.array_equal(np.sort(sigma), np.arange(n))
    cost = np.square(x - y[sigma]).sum() / n
    assert np.isclose(cost, stats["cost"], rtol=1e-12, atol=1e-14)
    a = np.fromfile(WORK / "earth.rgb", "u1").reshape(n, 3)
    b = np.fromfile(WORK / "galaxy.rgb", "u1").reshape(n, 3)[sigma]
    # Display copy: both endpoints quantised to 16 bits on one shared box
    # (a step of about 2e-5, far below a pixel), 18 bytes per pair.
    lo, hi = np.minimum(x.min(0), y.min(0)), np.maximum(x.max(0), y.max(0))
    q = lambda p: np.round((p - lo) / (hi - lo) * 65535).astype("<u2")
    raw = q(x).tobytes() + q(y[sigma]).tobytes() + a.tobytes() + b.tobytes()
    (OUT / "particles.bin.gz").write_bytes(gzip.compress(raw, 9, mtime=0))
    d = np.sqrt(np.square(x - y[sigma]).sum(1))
    stats.update(
        {
            "display_layout": "uint16 source xyz, uint16 target xyz, u8 source rgb, u8 target rgb",
            "display_box": [lo.tolist(), hi.tolist()],
            "display_data_sha256": hashlib.sha256(raw).hexdigest(),
            "displacement": {"rms": float(np.sqrt(cost)), "median": float(np.median(d)), "max": float(d.max())},
            "sampling": json.loads((WORK / "sampling.json").read_text()),
        }
    )
    # Publish metadata last, so a viewer cannot request a partially written plan.
    temporary = OUT / "metadata.json.tmp"
    temporary.write_text(json.dumps(stats, indent=2) + "\n")
    temporary.replace(OUT / "metadata.json")
    print(f"Packed and validated {n:,} 3D pairs; cost {cost:.12g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "pack"])
    parser.add_argument("--n", type=int, default=1_000_000)
    args = parser.parse_args()
    prepare(args.n) if args.action == "prepare" else pack()
