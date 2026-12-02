# From the Earth to a galaxy

One million points are drawn from the lights of the Earth at night, on a
sphere, and one million from a spiral galaxy. With \(x_i\) the lights and
\(y_j\) the stars, \(n = 10^6\), deblais solves the assignment problem in three
dimensions

\[
\min_{\sigma \in \mathfrak{S}_n} \; \sum_{i=1}^{n} |x_i - y_{\sigma(i)}|^2 ,
\]

exactly: \(n^2 = 10^{12}\) candidate pairs.

<iframe src="../demo/earth-galaxy/?embed" title="From the Earth to a galaxy, interactive 3D view"
        style="display: block; width: 100%; aspect-ratio: 4 / 3; border: 0; border-radius: 4px"></iframe>

Drag to turn, scroll (or pinch) to zoom. [Open the viewer in full
screen](demo/earth-galaxy/index.html).

Every light moves in a straight line, at constant speed, to the star the
optimal assignment gives it: this is the displacement interpolation of the
plan. The viewer runs in your browser and draws all one million particles at
every frame from the assignment itself (15 MB), not from a rendering of it.

## What you see

- **The globe** is only a mask that hides the lights of the far side of the
  Earth; it vanishes during the first percents of the journey.
- **The tear.** Halfway, the cloud splits along a dark sheet: the lights above
  the plane of the galaxy go up, those below go down, and none crosses. A
  sphere cannot be flattened onto a disk continuously at the least cost; the
  optimal map is discontinuous there, and the tear is where it jumps.
- **Paths** draws the straight trajectories of one particle in 29.

## The problem

The Earth is a sphere of radius 0.34. Points are drawn in proportion to the
warm night lights of the [Black Marble
2016](https://science.nasa.gov/earth/earth-observatory/earth-at-night/maps/)
map of NASA, weighted by the cosine of the latitude so that equal areas of
the globe count equally. The galaxy is **synthetic**: an exponential disk of
radius 0.56 with four logarithmic arms, a thickness that decreases outwards
and a bulge, tilted by 28°. Colours are for display only and do not enter the
cost.

## The result

| | |
| --- | --- |
| Pairs | 1,000,000 |
| Status | optimal, relative primal-dual gap 6 × 10⁻¹⁸ |
| Mean squared displacement | 0.069893 |
| Root mean square displacement | 0.264 (0.78 Earth radius) |
| Solver time | 1,437 s (24 min) on an Intel Core Ultra 9 185H, 20 threads |

The program checks that the plan is a permutation and recomputes its cost
from the coordinates before the data of the viewer is written.

## Reproduce it

[`examples/earth_galaxy.py`](https://github.com/keckj/deblais/blob/main/examples/earth_galaxy.py)
draws the two clouds and
[`examples/earth_galaxy_solve.cpp`](https://github.com/keckj/deblais/blob/main/examples/earth_galaxy_solve.cpp)
solves the assignment with deblais 1.2.1:

```console
$ python examples/earth_galaxy.py prepare
$ c++ -O3 -march=native -fopenmp -std=c++17 -I include examples/earth_galaxy_solve.cpp -o solve
$ ./solve .cache/earth-galaxy-1m/earth.f64 .cache/earth-galaxy-1m/galaxy.f64 .cache/earth-galaxy-1m/plan 20
$ python examples/earth_galaxy.py pack
```

## Data

Earth at night: NASA Earth Observatory, Black Marble 2016. The fonts of the
viewer, Instrument Serif and IBM Plex Mono, are under the SIL Open Font
License 1.1.
