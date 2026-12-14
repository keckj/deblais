# Growth of a population

[`population_growth.py`](https://github.com/keckj/deblais/blob/main/examples/population_growth.py)
reads the growth of a population of cells from two snapshots. Each cell is
a point in a plane, two coordinates of its state. Between the snapshots the
cells drift by about 0.15 upwards, divide and die: each one leaves a Poisson
number of descendants, of mean 0.3 on the far left and 3 on the far right.
There are 100,000 cells in the first snapshot and 165,681 in the second, and nothing tells which cell descends from which, nor how many
descendants a cell left.

[Unbalanced transport](unbalanced-transport.md) with a
[Kullback-Leibler penalty](unbalanced-transport.md#penalties-at-a-glance) answers
both, in expectation. Each cell of the second snapshot is one unit of mass,
fixed, that the plan may share among several likely ancestors. The mass
that a cell of the first snapshot sends is free: it is the number of
descendants it is expected to leave, and it pays a Kullback-Leibler penalty
for it. This penalty models growth: at the
optimum a cell sends \(e^{-f_i / \lambda}\), a factor that multiplies its
mass over the interval and never cancels it, where \(f\) is the potential
of the sources and \(\lambda\) the weight of the penalty, the price of
growth.

```python
plan = deblais.unbalanced.solve(x, y, np.ones(len(x)), np.ones(len(y)),  # one unit per cell
                                deblais.KL(0.1),                          # the sources pay
                                deblais.Fixed())                          # the targets are fixed
descendants = np.exp(-plan.f / 0.1)                           # what each cell sends
```

The two arguments give [one penalty per side](unbalanced-transport.md#one-penalty-per-side):
a weight of 0.1 for the cells of the first snapshot, in units of squared
distance, and `deblais.Fixed()` for the second, whose masses are kept.

![Two snapshots of a population, the growth of each cell read on the plan, and the median growth found against the true mean for three penalties](examples/growth.png)

The left panel draws 40,000 cells of each snapshot. On the right, each curve
is the median of the growth found among cells of nearly the same true mean,
in 24 groups of equal size.

The cells on the right tend to divide and those on the left to die: the
plan finds the mean number of descendants of each cell within a factor 1.24,
from the two clouds alone (the geometric mean, over the cells, of the ratio
between the growth found and the true mean, or its inverse). The weight sets
what counts as growth. The growth found always averages 1.66, the ratio of
the two snapshots, since the targets are fixed. A large weight (3) makes
growth expensive: the plan moves the cells instead and gives growths much
closer to that mean. A small one (0.1) lets each
place grow at its own pace, and the plan follows the true growth. A smaller
one still would read the drift of the cells as a loss behind and a growth
ahead: the plan cannot tell a population that moves from one that dies on
one side and divides on the other.

The model is a simplified one, in the spirit of
[Schiebinger et al. (2019)](https://doi.org/10.1016/j.cell.2019.01.006).
Theirs adds what is known of the division and death of each cell, a penalty
on both snapshots and an entropic blur. Here the plan is exact, a forest of
at most 265,680 routes, one fewer than the cells, with its dual certificate.
The solve takes 9 to 12 seconds with 8 threads, depending on the weight.

```bash
python examples/population_growth.py --threads 8
python examples/population_growth.py --cells 50000 --penalty 0.3
```

## Reference

- G. Schiebinger et al. *Optimal-transport analysis of single-cell gene
  expression identifies developmental trajectories in reprogramming.*
  Cell 176(4), pp. 928-943, 2019.
  [doi:10.1016/j.cell.2019.01.006](https://doi.org/10.1016/j.cell.2019.01.006).
