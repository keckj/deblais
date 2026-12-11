# Growth with a ceiling

!!! warning "Experimental"

    The penalties of this page are `deblais.Divergence` objects, a part of
    the interface that may change in a later version.

[`growth_ceiling.py`](https://github.com/keckj/deblais/blob/main/examples/growth_ceiling.py)
reads the growth of a population of cells on two snapshots taken less than
one cell cycle apart. Between them a cell dies, lives or divides once: it
leaves zero, one or two descendants, never three. As in the
[growth of a population](population-growth.md), the number of descendants
of a cell is the mass that it sends in an
[unbalanced transport](unbalanced-transport.md), and it pays a penalty on
that number:

\[
\min_{P \ge 0} \; \sum_{ij} P_{ij}\, |x_i - y_j|^2 + \lambda \sum_i D(r_i \mid 1),
\qquad P^\top \mathbf 1 = \mathbf 1, \quad r = P \mathbf 1 .
\]

The penalty is where the model of the growth goes. For cells that leave
their descendants independently, the cost of seeing \(r\) descendants a
cell where one was expected is the rate function of Cramér of the law of
the descendants:

| Law of the descendants | \(D(r \mid 1)\) | At \(r = 2\) |
| --- | --- | --- |
| Poisson | \(r \log r - r + 1\), the Kullback-Leibler divergence | a price, 0.39 |
| Two chances of one half | \(r \log r + (2 - r) \log(2 - r)\) | an infinite slope |
| Geometric | \(r \log r - (1 + r) \log \frac{1 + r}{2}\) | a price, 0.17 |

The second is the entropy of a mixture, or of Fermi-Dirac: no price lifts
a cell above two descendants. The third makes the large families cheaper
than the Kullback-Leibler divergence does. Neither is `deblais.TV`, `deblais.KL` or `deblais.L2`:
each is written as an expression, given in a `deblais.Divergence`, and solved exactly.

```python
r, a = deblais.penalty_symbols()
s = r / a
ceiling = a * (s * symox.log(s) + (2 - s) * symox.log(2 - s))

plan = deblais.unbalanced.solve(x, y, np.ones(len(x)), np.ones(len(y)),  # one unit per cell
                                deblais.Divergence(ceiling, 0.1),         # the sources pay
                                deblais.Fixed())                          # the targets are fixed
descendants = np.bincount(plan.source, plan.mass, len(x))     # what each cell sends
```

![Three penalties as functions of the number of descendants, the cells that the Kullback-Leibler penalty reads above two descendants, and the descendants read against the true rate for two penalties](examples/growth-ceiling.png)

The 60 000 cells of the first snapshot leave two descendants with a chance
that grows from left to right, and 63 096 cells make the second snapshot.
The three penalties are measured against the true mean number of
descendants of each cell:

| Penalty | Error of the rate (rms) | Cells read above two descendants | Most on one cell |
| --- | --- | --- | --- |
| Two chances of one half | 0.244 | none | 2.00 |
| Poisson (Kullback-Leibler) | 0.319 | 8.4% | 4.74 |
| Geometric | 0.362 | 9.5% | 8.38 |

With the Kullback-Leibler penalty, the cells ahead of the drift on the
side that divides are read as dividing more than once, up to 4.74
descendants, in an interval where no cell can (middle). With the ceiling
no cell is read above two. The medians of the two readings
are close (right); what the ceiling removes is the tail, the 99th
percentile, which stays under two for one and passes three for the other.

What helps is the ceiling, and not a match between the penalty and the law
of the data. On snapshots drawn with a law of Poisson or a geometric law
of the same rates, all below two, the penalty of the two chances still has
the smallest error (0.25 to 0.26 against 0.31 to 0.41 for the two others,
on 20 000 cells). And the weight counts: at \(\lambda = 0.3\) the
Kullback-Leibler penalty is slightly ahead (0.28 against 0.30).

The plans are exact, with their dual certificates under their own
penalties. Each plan is reached through a
[sequence of quadratic problems](unbalanced-transport.md#how-a-divergence-is-solved),
in 8 to 15 seconds for 60 000 cells with 6 threads.

The link between unbalanced transport and populations that branch is made
by [Baradat and Lavenant (2021)](https://arxiv.org/abs/2111.01666), for a
branching Brownian motion and an entropic transport. The model here is a
simplified one, in the spirit of
[Schiebinger et al. (2019)](https://doi.org/10.1016/j.cell.2019.01.006).

```bash
python examples/growth_ceiling.py
python examples/growth_ceiling.py --cells 100000 --penalty 0.05
```

## References

- G. Schiebinger et al. *Optimal-transport analysis of single-cell gene
  expression identifies developmental trajectories in reprogramming.*
  Cell 176(4), pp. 928-943, 2019.
  [doi:10.1016/j.cell.2019.01.006](https://doi.org/10.1016/j.cell.2019.01.006)
- A. Baradat, H. Lavenant. *Regularized unbalanced optimal transport as
  entropy minimization with respect to branching Brownian motion.* 2021.
  [arXiv:2111.01666](https://arxiv.org/abs/2111.01666)
