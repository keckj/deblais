# Growth with a ceiling

[`growth_ceiling.py`](https://github.com/keckj/deblais/blob/main/examples/growth_ceiling.py)
reads the growth of a population of cells from two snapshots taken less
than one cell cycle apart. Between them a cell dies, lives or divides once:
it leaves zero, one or two descendants, never three. As in the
[growth of a population](population-growth.md), the number of descendants
of a cell is the mass it sends in an
[unbalanced transport](unbalanced-transport.md), and it pays a penalty on
that number:

\[
\min_{P \ge 0} \; \sum_{ij} P_{ij}\, |x_i - y_j|^2 + \lambda \sum_i D(r_i \mid 1),
\qquad P^\top \mathbf 1 = \mathbf 1, \quad r = P \mathbf 1 .
\]

The penalty carries the model of growth. Each penalty below is the Cramér
rate function of a law of the descendants of mean one: for a large group
of independent cells, the cost per cell of seeing them average \(r\)
descendants where one was expected. Here it serves as a convex penalty on
the mean read on each cell:

| Law of the descendants | \(D(r \mid 1)\) | At \(r = 2\) |
| --- | --- | --- |
| Poisson of mean 1 | \(r \log r - r + 1\), the Kullback-Leibler divergence | 0.39, a finite slope |
| Two chances of one half, binomial \(B(2, 1/2)\) | \(r \log r + (2 - r) \log(2 - r)\) | 1.39, an infinite slope, nothing beyond |
| Geometric on 0, 1, 2, ... of parameter 1/2 | \(r \log r - (1 + r) \log \frac{1 + r}{2}\) | 0.17, a finite slope |

The second is the entropy of a mixture, or Fermi-Dirac entropy: its value
at two is finite, but its slope is infinite there, so no price lifts a
cell above two descendants. The third makes large families cheaper
than the Kullback-Leibler divergence does. Neither is `deblais.TV`,
`deblais.KL` or `deblais.L2`: each is written as an expression, passed in a
`deblais.Divergence`, and solved exactly.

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

A cell of the first snapshot at \(x\) leaves \(B(2, m(x)/2)\)
descendants, of mean \(m(x) = 0.2 + 1.7 / (1 + e^{-4 x_1})\): the left
side dies, the right side divides. The 60,000 cells of the first snapshot
leave 63,096 cells in the second. The three penalties are measured against the true mean
number of descendants of each cell:

| Penalty | Error of the rate (rms) | Cells read above two descendants | Most on one cell |
| --- | --- | --- | --- |
| Two chances of one half | 0.244 | none | 2.00 |
| Poisson (Kullback-Leibler) | 0.319 | 8.4% | 4.74 |
| Geometric | 0.362 | 9.5% | 8.38 |

With the Kullback-Leibler penalty, the cells ahead of the drift on the side
that divides are read as dividing more than once, up to 4.74 descendants,
in an interval where no cell can (middle). With the ceiling no cell is read
above two. On the right the cells are grouped in 24 bins of their true
rate: the medians of the two readings are close, and the shaded bands, the
middle half of each bin, overlap. What the ceiling removes is the tail:
the 99th percentile of each bin, dotted, stays under two with the ceiling
and passes three with Kullback-Leibler in the bins of highest rate.

The three penalties do not bend as much at one: their second derivatives
there are 2, 1 and 1/2. Given the same curvature, with weights 0.1, 0.2 and
0.4, the ceiling stays ahead: errors of 0.244, 0.287 and 0.308, with 0%,
6.2% and 6.8% of the cells above two.

What helps is the ceiling, not a match between the penalty and the law of
the data. In separate runs, not in the script, on 20,000 cells drawn from
a Poisson or a geometric law with the same rates, the penalty of the two
chances still had the smallest error (0.25 to 0.26, against 0.31 to 0.41
for the other two). The weight matters too: at \(\lambda = 0.3\) the
Kullback-Leibler penalty is slightly ahead (0.28 against 0.30).

The plans are exact, with their dual certificates under their own
penalties. All three, Kullback-Leibler included, are passed as a `deblais.Divergence`.
Each plan is reached through a
[sequence of quadratic problems](unbalanced-transport.md#how-a-divergence-is-solved),
in 8 to 15 seconds for 60,000 cells with 6 threads.

[Baradat and Lavenant (2021)](https://arxiv.org/abs/2111.01666) link
unbalanced transport to branching populations, for a branching Brownian
motion and an entropic transport. The model here is a simplified one, in
the spirit of
[Schiebinger et al. (2019)](https://doi.org/10.1016/j.cell.2019.01.006).

```bash
python examples/growth_ceiling.py --threads 6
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
