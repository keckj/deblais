# Growth of a population

[`population_growth.py`](https://github.com/keckj/deblais/blob/main/examples/population_growth.py)
reads the growth of a population of cells on two snapshots.
Each cell is a point of a plane, two coordinates of its state. Between the
snapshots the cells drift, divide and die: 100 000 cells in the first,
165 681 in the second, and nothing tells which cell descends from which,
nor how many descendants a cell left.

[Unbalanced transport](unbalanced-transport.md) with a
[Kullback-Leibler penalty](unbalanced-transport.md#three-penalties) answers
both. Each cell of the second snapshot has one
ancestor, so the masses of the targets are fixed. The mass that a cell of
the first snapshot sends is free: it is the number of descendants it is
expected to leave, and it pays a Kullback-Leibler penalty to leave one.
This penalty is the one of a growth: at the optimum a cell sends
\(e^{-f_i / \lambda}\), a factor that multiplies its mass over the interval
and never cancels it, where \(f\) is the potential of the sources and
\(\lambda\) the penalty, the price of growth.

```python
plan = deblais.unbalanced.solve(x, y, np.ones(len(x)), np.ones(len(y)),  # one unit per cell
                                deblais.KL(0.1),                          # the sources pay
                                deblais.Fixed())                          # the targets are fixed
descendants = np.exp(-plan.f / 0.1)                           # what each cell sends
```

The two penalties give [one penalty per side](unbalanced-transport.md#one-penalty-per-side):
a weight of 0.1 for the cells of the first snapshot, in the unit of the
squared distances, and `deblais.Fixed()` for the second, whose masses are
kept.

![Two snapshots of a population, the growth of each cell read on the plan, and the growth found against the true one for three penalties](examples/growth.png)

The cells of the right side divide and those of the left side die: the plan
finds the growth of each cell within a factor 1.24 on average, with no other
data than the two clouds. The penalty sets what counts as growth. A large
one (3) makes the growth dear: the plan moves the cells instead and gives
nearly the same growth to all, the mean of the population. A small one
(0.1) lets each place grow at its own pace, and the plan follows the true
growth. A smaller one still would read the drift of the cells itself as a
loss behind and a growth ahead: the plan cannot tell a population that
moves from one that dies on one side and divides on the other.

The model is a simplified one, in the spirit of
[Schiebinger et al. (2019)](https://doi.org/10.1016/j.cell.2019.01.006).
Theirs adds what is known of the division and of the death of each cell, a
penalty on both snapshots and an entropic blur. Here the plan is exact, a
forest of 265 000 routes at most, with its dual certificate: the solve
takes 9 to 12 seconds with 8 threads, depending on the penalty.

```bash
python examples/population_growth.py
python examples/population_growth.py --cells 50000 --penalty 0.3
```

## Reference

- G. Schiebinger et al. *Optimal-transport analysis of single-cell gene
  expression identifies developmental trajectories in reprogramming.*
  Cell 176(4), pp. 928-943, 2019.
  [doi:10.1016/j.cell.2019.01.006](https://doi.org/10.1016/j.cell.2019.01.006).
