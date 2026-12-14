# Cut and fill

[`earthworks.py`](https://github.com/keckj/deblais/blob/main/examples/earthworks.py)
solves the problem the library is named after. In 1781 Monge asked how to
move the earth of the cuts (*déblais*) into the fills (*remblais*) with the
least work, the volume times the distance. A site of 41 hectares is graded
to a level platform, on cells of 10 m: 582,000 m³ stand above the level and
497,000 m³ are missing below it. `solve_grid` reads the two volumes of each
cell, and the cost is the distance itself (`p=1`).

Hauling as much as possible, the whole fill, is not the cheapest. Past some distance, 400 m here, it
costs less to leave the earth of a cut on a spoil heap and to buy the earth
of a fill from a borrow pit. [Unbalanced transport](unbalanced-transport.md)
with a [total variation penalty](unbalanced-transport.md#penalties-at-a-glance)
takes these prices: each cubic metre spoiled and each cubic metre borrowed
pays a penalty of 200 m, so a haul longer than 400 m never pays. One solve chooses both the volume to haul and which
earth moves:

```python
plan = deblais.unbalanced.solve_grid(cut, fill, deblais.TV(400 / 2), spacing=10, p=1)
plan.cost              # the price of the work: haul, spoil and borrow
plan.transported_mass  # the volume hauled
```

![A site with its cuts and fills, the haul of least price, and the share of the largest haul against the limit of an economical haul](examples/earthworks.png)

The haul of least price moves 378,000 m³, 76% of the largest possible
haul, 243 m on average, and no shipment travels further than 400 m. The far
end of the cut is spoiled and the far side of the hollow is filled from a
pit, and the plan draws the border between them; a cell is colored by what
happens to more than half of its earth. The work costs 5% less than hauling
everything. The curve on the right gives the hauled volume for other
limits, one solve each: everything is hauled past 582 m, the marginal price
`potential_mass` of the full haul, the cost of one more cubic metre, which
no haul of the plan exceeds. Cells with no earth to move take no part in
the solve: the transport between 2,387 cells of cut and 1,728 cells of fill
takes 0.5 second with 4 threads.

In a map, the cuts and the fills lie on top of each other. The view below
draws the ground in relief, heights ten times higher, with one arc for each
shipment of the plan; the slider of the limit switches between the plans of
the curve, and Grade levels the site to its platform.

<iframe src="../demo/earthworks/?embed" title="Cut and fill, interactive 3D view"
        style="display: block; width: 100%; aspect-ratio: 16 / 10; border: 0; border-radius: 4px"></iframe>

Drag to turn, scroll (or pinch) to zoom, and click a cell to see only its
own hauls. [Open the site in full screen](demo/earthworks/index.html), or
read the [page of the demo](earthworks-3d.md), with the plans of other
limits.

```bash
python examples/earthworks.py --threads 4
python examples/earthworks.py --limit 250 --rows 120 --cols 180
python examples/earthworks.py --demo    # also writes the data of the 3D view
```
