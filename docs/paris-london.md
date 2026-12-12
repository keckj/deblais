# Paris to London

Ten million grains of sand are spread along the streets of Paris, and ten
million along the streets of London. Which grain of Paris should go to which
point of London so that the grains travel the least, measured by squared
distance? With \(x_i\) the grains of Paris and \(y_j\) the points of London,
\(n = 10^7\), this is the assignment problem

\[
\min_{\sigma \in \mathfrak{S}_n} \; \sum_{i=1}^{n} |x_i - y_{\sigma(i)}|^2 ,
\]

over the \(n!\) permutations \(\sigma\): \(n^2 = 10^{14}\) candidate pairs,
solved exactly.

<iframe id="paris-london" src="../demo/paris-london/?embed" title="Paris to London, interactive view"
        style="display: block; width: 100%; aspect-ratio: 5 / 6; border: 0; border-radius: 4px"></iframe>
<script>
  // The viewer reports its height, so that the frame never scrolls
  addEventListener("message", (e) => {
    const frame = document.getElementById("paris-london");
    if (e.source === frame.contentWindow && e.data && e.data.deblaisHeight) {
      frame.style.aspectRatio = "auto";
      frame.style.height = e.data.deblaisHeight + "px";
    }
  });
</script>

Ctrl + scroll (or a pinch on a touchpad) zooms on a street, a drag pans. [Open the viewer in
full screen](demo/paris-london/index.html) or
[watch the film (MP4, 12 s)](demo/paris-london/paris-london.mp4).

Each grain moves in a straight line from its place in Paris to the place in
London that the optimal assignment gives it: this is the displacement
interpolation between the two cities. The viewer runs in your browser and
loads the assignment itself (20 MB), not a rendering of it.

## The problem

Both maps are 6 km squares, north up, centered on the Seine by the Pont Neuf
and on the Thames by Waterloo Bridge, and laid on top of each other: a
displacement is measured between the two squares, not between the two
cities. The streets come from OpenStreetMap.
Each street segment receives grains in proportion to its length times a width
set by the class of the road (motorway, primary, residential, ...), spread
along the segment and across that width. Each city gets exactly \(10^7\)
grains of equal mass (the script gives each \(1/n\)), so an optimal plan is a
permutation.

These clouds are nothing like the random clouds of the
[performance](performance.md) page: the points lie on lines, in dense
clusters, with large empty blocks in between, and the two street networks have
nothing in common. Many plans have nearly the same cost, which makes the
problem hard for any exact solver.

## The result

| | |
| --- | --- |
| Grains per city | 10,000,000 |
| Status | optimal, primal and dual values equal |
| Root mean square displacement \(\sqrt{\tfrac1n \sum_i \lvert x_i - y_{\sigma(i)} \rvert^2}\) | 201.87 m |
| Solver time | 5,078 s (1 h 25 min) on 2 × AMD EPYC 9655, 192 threads |
| Peak memory | 31 GB |

The assignment was computed by the solver that deblais grew from (the same
algorithm, before auctions were added for assignment problems) and checked
independently: every point of London is used once, and the cost recomputed
from the coordinates matches the reported one.

## Reproduce it

[`examples/paris_london.py`](../examples/paris_london.py) rebuilds the two
clouds from the viewer data and solves the assignment with deblais. Keeping
one grain in 100 gives a problem of \(10^5\) points per city:

```console
$ python examples/paris_london.py --stride 100 --threads 4
100,000 grains per city, 4 threads
optimal in 3.31 s (decomposition), rms displacement 201.93 m
$ python examples/paris_london.py --check
published assignment: mean squared displacement 40,752.6 m², rms 201.87 m
```

`--stride 1` solves the full problem; it needs about 30 GB of memory and a
large machine.

## Data

The street networks and the data derived from them (the grains and the
assignment) are distributed under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), via
[OpenFreeMap](https://openfreemap.org/) and
[OpenMapTiles](https://openmaptiles.org/). The fonts of the viewer, Instrument
Serif and IBM Plex Mono, are under the SIL Open Font License 1.1.
