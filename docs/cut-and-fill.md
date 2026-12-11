# Cut and fill

[`earthworks.py`](https://github.com/keckj/deblais/blob/main/examples/earthworks.py)
solves the problem the library is named after. In 1781 Monge asked how to
move the earth of the cuts (*déblais*) into the fills (*remblais*) with the
least work, the volume times the distance. A site of 41 hectares is graded
to a level platform, on cells of 10 m: 582 000 m³ stand above the level and
497 000 m³ are missing below it. `solve_grid` reads the two volumes of each
cell, and the cost is the distance itself (`p=1`).

Hauling all of it is not the cheapest work. Past some distance, 400 m here,
it costs less to leave the earth of a cut on a spoil heap and to buy the
earth of a fill from a borrow pit. [Unbalanced transport](unbalanced-transport.md)
with a [total variation penalty](unbalanced-transport.md#three-penalties)
takes these prices: each cubic metre spoiled and each cubic metre borrowed
pays a penalty of 200 m, so a cubic metre is hauled while its haul is
shorter than 400 m. The solver chooses the volume to haul and which earth
moves, in one solve:

```python
plan = deblais.unbalanced.solve_grid(cut, fill, deblais.TV(400 / 2), spacing=10, p=1)
plan.cost              # the price of the work: haul, spoil and borrow
plan.transported_mass  # the volume hauled
```

![A site with its cuts and fills, the haul of least price, and the hauled volume against the limit of an economical haul](examples/earthworks.png)

The haul of least price moves 378 000 m³, 76 % of the largest possible
haul, 243 m on average, and no shipment travels further than 400 m. The far
end of the cut is spoiled and the far side of the hollow is filled from a
pit: the plan draws the border between them. The work costs 5 % less than
the haul of everything, whose last cubic metre travels 582 m. The curve on
the right gives the hauled volume for other limits, one solve each: past
580 m everything is hauled. The cells without earth to move take no part in
the solve: the transport between 2 387 cells of cut and 1 728 cells of fill
takes 0.5 second with 4 threads.

```bash
python examples/earthworks.py
python examples/earthworks.py --limit 250 --rows 120 --cols 180
```
