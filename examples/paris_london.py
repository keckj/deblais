# SPDX-License-Identifier: MIT OR Apache-2.0
"""Optimal assignment between the streets of Paris and the streets of London.

Rebuilds the two clouds of the interactive example of the documentation
(https://keckj.github.io/deblais/paris-london/): grains spread along the
streets of a 6 km square of each city, 10 million per city, with unit masses.
Their optimal transport is a one-to-one matching, solved here by deblais.

    python examples/paris_london.py --stride 100          # 100,000 grains per city
    python examples/paris_london.py --check               # cost of the published assignment
    python examples/paris_london.py --out sigma.i32       # all 10 million grains

The full problem needs about 30 GB of memory and a large machine. The street
data is derived from OpenStreetMap (ODbL 1.0): (c) OpenStreetMap contributors,
via OpenFreeMap and OpenMapTiles.
"""

import argparse
import gzip
import time
import urllib.request
from pathlib import Path

import numpy as np

SITE = "https://keckj.github.io/deblais/demo/paris-london/"
COUNT = 10_000_000
METERS = 6000.0 / 65535.0  # the coordinates span 6 km in 65535 units


def fetch(name: str, cache: Path) -> bytes:
    """Reads a file of the example, downloaded once into ``cache``."""
    path = cache / name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SITE + name, path)
    return gzip.decompress(path.read_bytes())


def grains(blocks: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Spreads the grains along the street segments, as the viewer does.

    Each block of 13 float32 holds a number of grains ``n``, then for each city
    the two ends of a street segment and its half-width vector. Grain ``i`` of
    a block sits at ``(i + 1/2) / n`` along the segment, shifted across it by a
    pseudo-random amount that only depends on the block and on ``i``.

    :returns: the points of Paris and of London, shape ``(10**7, 2)``, in
        units of 6000 / 65535 meters. Grain ``k`` of both clouds comes from
        the same block.
    """
    b = np.frombuffer(blocks, dtype="<f4").reshape(-1, 13).astype(np.float64)
    n = b[:, 0].astype(np.int64)
    if n.sum() != COUNT:
        raise ValueError("unexpected number of grains")
    block = np.repeat(np.arange(len(n)), n)
    i = np.arange(COUNT) - np.repeat(np.cumsum(n) - n, n)
    # seed_{i+1} = A * seed_i + C (mod 2**32), applied i + 1 times to the seed
    # of the block: precompute the powers of the affine map
    steps = int(n.max()) + 1
    mult = np.empty(steps, dtype=np.uint64)
    add = np.empty(steps, dtype=np.uint64)
    mult[0], add[0] = 1, 0
    mask = np.uint64(0xFFFFFFFF)
    for s in range(1, steps):
        mult[s] = (mult[s - 1] * np.uint64(1664525)) & mask
        add[s] = (add[s - 1] * np.uint64(1664525) + np.uint64(1013904223)) & mask
    seed0 = ((13 * np.arange(len(n), dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B1)) & mask
    seed = (mult[i + 1] * seed0[block] + add[i + 1]) & mask
    across = seed.astype(np.float64) / 2147483648.0 - 1.0
    along = (i + 0.5) / n[block]
    r = b[block]
    cities = []
    for o in (1, 7):  # Paris, then London
        start, end, half = r[:, o : o + 2], r[:, o + 2 : o + 4], r[:, o + 4 : o + 6]
        cities.append(start + along[:, None] * (end - start) + across[:, None] * half)
    return cities[0], cities[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stride", type=int, default=100, help="keep one grain in STRIDE (1: the full problem)")
    parser.add_argument("--threads", type=int, default=0, help="OpenMP threads (0: OMP_NUM_THREADS)")
    parser.add_argument("--cache", type=Path, default=Path("paris-london"), help="where to keep the downloaded data")
    parser.add_argument("--out", type=Path, help="write the assignment (int32, London grain of every Paris grain)")
    parser.add_argument("--check", action="store_true", help="only evaluate the published assignment")
    args = parser.parse_args()

    paris, london = grains(fetch("streets.bin.gz", args.cache))
    if args.check:
        sigma = np.concatenate(
            [np.frombuffer(fetch(f"assignment-{p}.i32.gz", args.cache), dtype="<i4") for p in range(4)]
        )
        if np.unique(sigma).size != COUNT:
            raise ValueError("the published assignment is not a permutation")
        d = paris - london[sigma]
        cost = np.einsum("ij,ij->", d, d)
        print(
            f"published assignment: mean squared displacement {cost / COUNT * METERS**2:,.1f} m², "
            f"rms {np.sqrt(cost / COUNT) * METERS:.2f} m"
        )
        return

    import deblais  # after the data, so that a failed download fails fast

    x, y = paris[:: args.stride], london[:: args.stride]
    print(f"{len(x):,} grains per city, {args.threads or deblais.openmp_info()['threads']} threads")
    t = time.perf_counter()
    plan = deblais.solve(x, y, options=deblais.Options(threads=args.threads))
    seconds = time.perf_counter() - t
    sigma = plan.assignment()
    print(f"{plan.status} in {seconds:.2f} s ({plan.method}), rms displacement " f"{np.sqrt(plan.cost) * METERS:.2f} m")
    if args.out:
        sigma.astype("<i4").tofile(args.out)


if __name__ == "__main__":
    main()
