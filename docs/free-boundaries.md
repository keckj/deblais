# Free boundaries

[`free_boundaries.py`](https://github.com/keckj/deblais/blob/main/examples/free_boundaries.py)
looks at the choice a [partial transport](partial-transport.md) makes. Two
shapes of uniform density lie apart on a grid, an ellipse on the left and a
crescent on the right. A partial transport moves an amount \(m\) of the
ellipse into the crescent with the least total squared distance, and
chooses which part of each shape takes part: the active regions.

Caffarelli and McCann proved that for disjoint shapes this choice is unique
and that the active regions grow with \(m\), and studied the regularity of
their boundaries inside the shapes: the free boundaries. The script solves a
sweep of amounts, from 5% to 95% of the crescent, and colors each cell by
the smallest amount for which more than half of it moves:

```python
for fraction in np.linspace(0.05, 0.95, 19):
    plan = deblais.solve_grid(a, b, spacing=1 / size, mass=fraction * most)
    plan.potential_mass  # the marginal price: what one more unit costs
```

![The parts of an ellipse and a crescent that a partial transport moves, for growing amounts, and the square root of the marginal price against the amount](examples/free-boundaries.png)

The nearest parts, the tips of the crescent and the right edge of the
ellipse, move first. As \(m\) grows the active regions spread away from each
other, and each region contains those of the smaller amounts, as the theory
says and as the script checks: no cell of the sweep stops moving when the
amount grows, so its color tells when it joins. The outlined curves are the
free boundaries at 25, 50 and 75%. Each follows the shape of the other side: in the ellipse they bend
into a chevron that points at the hollow of the crescent. The grey cells,
the far side of each shape, move for none of the amounts.

The film grows the amount by steps of 1%, one solve each, until the
crescent is full, and draws the plan of each step: a segment joins the
centre of what a block of 10 × 10 cells of the ellipse ships to the centre
of where it goes. The front of the ellipse feeds the tips of the crescent,
and the cells that join later go further, to its far side.

<video controls loop muted playsinline style="width: 100%; border-radius: 4px; background: white">
  <source src="../examples/free-boundaries.mp4" type="video/mp4">
</video>

The multiplier `plan.potential_mass` is the marginal price of the amount:
one more unit costs about that much, the slope of the least cost against
\(m\). It bounds the squared distance of every unit moved, but is not the
squared distance of any one of them. Its square root grows from 0.19 at 5%
to 0.63 at 95%, and stays above the root mean squared distance of the whole
plan: the least cost is convex in \(m\) and zero at \(m = 0\), so its
slope is above its mean. On a 240 × 240 grid, with 9,226 cells in the
ellipse and 7,064 in the crescent, the 19 solves take 16 seconds with 8
threads.

```bash
python examples/free_boundaries.py --threads 8
python examples/free_boundaries.py --size 160 --steps 10
python examples/free_boundaries.py --video free-boundaries.mp4
```

## Reference

- L. A. Caffarelli, R. J. McCann. *Free boundaries in optimal transport and
  Monge-Ampère obstacle problems.* Annals of Mathematics 171(2),
  pp. 673-730, 2010.
  [doi:10.4007/annals.2010.171.673](https://doi.org/10.4007/annals.2010.171.673).
