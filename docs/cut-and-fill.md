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
earth of a fill from a borrow pit. [Partial transport](partial-transport.md)
hauls a volume \(m\) only, and the solver chooses which earth moves. Its
multiplier `plan.potential_mass` is the distance of the last cubic metre: no
shipment of the plan travels further. The price of the whole work, the haul
plus 400 m for each cubic metre that is not hauled, is least for the volume
whose multiplier is 400 m. The multiplier grows with \(m\), so a bisection
finds it.

![A site with its cuts and fills, the haul of least price, and the distance of the last cubic metre against the hauled volume](examples/earthworks.png)

The haul of least price moves 378 000 m³, 76 % of the largest possible
haul, 243 m on average. The far
end of the cut is spoiled and the far side of the hollow is filled from a
pit: the plan draws the border between them. The work costs 5 % less than
the haul of everything, whose last cubic metre travels 582 m. The cells
without earth to move take no part in the solves: 39 partial transports
between 2 387 cells of cut and 1 728 cells of fill take 23 seconds on a
laptop with 8 cores.

```bash
python examples/earthworks.py
python examples/earthworks.py --limit 250 --rows 120 --cols 180
```
