# A site in relief

A site of 41 hectares is graded to a level platform. Its cuts hold
582,000 m³ above the level, its fills miss 497,000 m³ below it, and every
cubic metre can be hauled, left on a spoil heap or bought from a borrow pit.
With \(a_i\) the volume of cut cell \(i\), \(b_j\) the volume missing in fill
cell \(j\), and \(P_{ij}\) the volume hauled from one to the other, deblais
solves

\[
\min_{P \ge 0} \; \sum_{i,j} P_{ij} \, |x_i - y_j|
\; + \; \frac{\ell}{2} \sum_i \Big| a_i - \sum_j P_{ij} \Big|
\; + \; \frac{\ell}{2} \sum_j \Big| b_j - \sum_i P_{ij} \Big| ,
\]

exactly. This is [unbalanced transport](unbalanced-transport.md) with a
total variation penalty of \(\ell / 2\) in metres: a cubic metre spoiled and
one borrowed cost \(\ell\) together, the length of the haul that would
replace them, so no haul longer than the limit \(\ell\) is worth it.

<iframe src="../demo/earthworks/?embed" title="Cut and fill, interactive 3D view"
        style="display: block; width: 100%; aspect-ratio: 16 / 10; border: 0; border-radius: 4px"></iframe>

Drag to turn, scroll (or pinch) to zoom, and click a cell to see only its
own hauls. Move the limit to switch between plans, and press Grade (or the
space bar) to level the site to its platform. [Open the site in full
screen](demo/earthworks/index.html).

## What the view shows

The ground is drawn in relief, its heights ten times higher, on cells of
10 m. A cut is shaded by the share of its earth that is hauled, from yellow
(all spoiled) to red (all hauled); a fill by the share of its earth that
comes from the cuts, from light blue (all borrowed) to blue. Each arc is one
shipment of the plan. The spoil heap and the borrow heap stand on either
side of the site, as paraboloids 12 m high that hold the volumes of the
plan. The model prices them but does not place them: the price of the work
does not depend on where they stand.

## The limit decides

Each limit is one solve, from the same two grids of volumes. A short limit
hauls only the earth of a cut to the fill next to it; from 582 m on, the
whole fill is hauled and only the 85,000 m³ that the fills cannot take are
spoiled.

| Limit \(\ell\) | Hauled | Spoiled | Borrowed | Mean haul | Longest haul |
| --- | --- | --- | --- | --- | --- |
| 80 m | 21,900 m³ | 560,200 m³ | 475,200 m³ | 53 m | 80 m |
| 200 m | 126,400 m³ | 455,600 m³ | 370,600 m³ | 131 m | 199 m |
| 400 m | 378,100 m³ | 203,900 m³ | 118,900 m³ | 243 m | 397 m |
| 520 m | 477,000 m³ | 105,000 m³ | 20,000 m³ | 287 m | 517 m |
| 600 m | 497,000 m³ | 85,000 m³ | 0 | 297 m | 560 m |

No haul is ever longer than its limit. Past 582 m, the marginal price of
the full haul, a longer limit changes the price of the work but not the
plan: the longest haul stays at 560 m.

## Reproduce it

```console
$ python examples/earthworks.py --demo
```

[`examples/earthworks.py`](https://github.com/keckj/deblais/blob/main/examples/earthworks.py)
builds the site, solves it for 25 limits from 40 m to 1,000 m and writes
the data of the view. The page of the example, [cut and fill](cut-and-fill.md),
has the figure and the code.
