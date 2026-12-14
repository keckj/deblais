# A zoo of penalties

[`penalty_zoo.py`](https://github.com/keckj/deblais/blob/main/examples/penalty_zoo.py)
solves the same [unbalanced transport](unbalanced-transport.md) under eight
divergences and shows what each one keeps. Two shapes of uniform density lie
apart, an ellipse and a crescent of 40,000 points each. The plan ships what
is worth shipping and gives up the rest, at the price of a divergence \(D\)
between the mass that the plan keeps of a point, \(r\), what a source ships
or a target receives, and the mass the point had, \(a\):

\[
\min_{P \ge 0} \; \sum_{ij} P_{ij}\, |x_i - y_j|^2
+ \lambda \Big( \sum_i D(r_i \mid a_i) + \sum_j D(s_j \mid b_j) \Big),
\qquad r = P \mathbf 1, \quad s = P^\top \mathbf 1 .
\]

At the optimum the plan keeps the fraction \(u = r / a = \ell(f / \lambda)\)
of a point of potential \(f\), where \(\ell\) is
[the law of the divergence](unbalanced-transport.md#how-a-divergence-is-solved):
the solution of \(D'(r \mid a) + q = 0\) at the price \(q = f / \lambda\),
and zero beyond the price where this solution reaches zero. The seven smooth
divergences are scaled to the same curvature at \(r = a\): they agree on
small changes of mass and differ only by their tails. The total variation
has a corner there instead, and serves as the reference. With \(u = r / a\):

| Divergence | \(D(r \mid a) / a\) | Law \(\ell(q)\) | Tail |
| --- | --- | --- | --- |
| Total variation | \(\lvert u - 1 \rvert\) | 1 below \(q = 1\), 0 above | all or nothing |
| Pearson | \((u - 1)^2 / 2\) | \(\max(1 - q, 0)\) | zero at \(q = 1\) |
| Power 3 | \(\tfrac94 u^{4/3} - 3 u + \tfrac34\) | \(\max(1 - q/3, 0)^3\) | zero at \(q = 3\) |
| Fermi-Dirac | \(\big(u \log u + (2 - u) \log(2 - u)\big) / 2\) | \(2 / (1 + e^{2q})\) | \(e^{-2q}\), and 2 at most |
| Kullback-Leibler | \(u \log u - u + 1\) | \(e^{-q}\) | \(e^{-q}\) |
| Jensen-Shannon | \(2 u \log u - 2 (1 + u) \log \tfrac{1 + u}{2}\) | \(1 / (2 e^{q/2} - 1)\), \(q > -2 \log 2\) | \(e^{-q/2}\) |
| Hellinger | \(2 (\sqrt u - 1)^2\) | \(1 / (1 + q/2)^2\), \(q > -2\) | \(q^{-2}\) |
| Burg | \(u - 1 - \log u\) | \(1 / (1 + q)\), \(q > -1\) | \(q^{-1}\) |

The total variation keeps a point whole below the price 1 and drops it
above. At the price 1 exactly any fraction is optimal: here the points have
equal masses and the plan keeps each one whole or not at all, but with
other masses a point can be kept in part.

Five of the eight belong to one family, the power divergences of Cressie
and Read, whose law is \((1 - q/k)^k\): Pearson for \(k = 1\), the power 3,
Kullback-Leibler as \(k\) goes to infinity, Hellinger for \(k = -2\) and
Burg for \(k = -1\). With a positive \(k\) the law reaches zero at the
price \(k\) and stays there; with a negative one it never does, and decays
as the power \(k\) of the price.

```python
r, a = deblais.penalty_symbols()
u = r / a
hellinger = 2 * a * (symox.sqrt(u) - 1) ** 2
burg = a * (u - 1 - symox.log(u))

plan = deblais.unbalanced.solve(x, y, masses, masses, deblais.Divergence(burg, 0.03))
kept = np.bincount(plan.source, plan.mass, len(x)) / masses   # the fraction kept of each point
```

![The law of eight divergences with points of the seven smooth plans on them, and the fraction kept of each point of two shapes under each divergence](examples/penalty-zoo.png)

On the left, each curve is a law and each dot a point of a plan of the
seven smooth divergences, placed at its price \(f / \lambda\) and the
fraction kept, 28 points per plan spread along the curve. The dots fall on
the curve of their divergence: this is the optimality condition of the
marginals, seen point by point. On the right, the fraction kept, averaged
over the 8 points nearest to each pixel; grey marks where most of them are
dropped, and the percentages count the points themselves. The tail of the
law draws the picture.

- The [total variation](partial-transport.md) keeps all or nothing: the
  shipped mass lies behind a free boundary, the one of
  [Caffarelli and McCann](https://doi.org/10.4007/annals.2010.171.673) and
  [Figalli](https://doi.org/10.1007/s00205-008-0212-7), and 87% of the
  points are left with nothing.
- The chi-square of Pearson, which bounds the marginals in the robust
  transport of [Balaji et al.](https://arxiv.org/abs/2010.05862), and the
  power divergences of
  [Cressie and Read](https://doi.org/10.1111/j.2517-6161.1984.tb01318.x)
  with a positive exponent reach an exact zero at a finite price. The free boundary remains, with a
  shaded band in front of it: nothing is left on 86% of the points under
  Pearson, and on 47% under the power 3.
- From the Fermi-Dirac entropy on, no point is ever let go. Under the
  Kullback-Leibler divergence of
  [Liero, Mielke and Savaré](https://doi.org/10.1007/s00222-017-0759-8) and
  [Chizat et al.](https://doi.org/10.1090/mcom/3303) the fraction kept
  decays exponentially with the price. The Jensen-Shannon divergence, the
  squared Hellinger distance and the Burg entropy (the Itakura-Saito divergence) have heavier and heavier
  tails. At a price of 6, a point keeps 1/403 of its mass under
  Kullback-Leibler and 1/7 under Burg: the far side of each shape stays in
  the plan.
- The tail on the other side counts too. A point close to the other shape
  has a negative price and takes more than its mass: 1.09 times under
  Kullback-Leibler and 2.33 under Burg, whose law has a pole at
  \(q = -1\). The Fermi-Dirac entropy keeps a point under twice its mass at
  any price. Here no point takes more than its mass under Fermi-Dirac,
  Pearson and the power 3.

For the same weight \(\lambda = 0.03\), and the same curvature but for the
total variation, the plans ship from 0.04 (Pearson) to 0.32 (Burg) of a
total mass of 1.

Every plan is exact, with its dual certificate under its own divergence.
The total variation is solved as a [partial transport](partial-transport.md);
the script passes the seven others as Symox expressions to
`deblais.Divergence`, reached through a
[sequence of quadratic problems](unbalanced-transport.md#how-a-divergence-is-solved)
tangent to their divergence.

For these positive masses, you can also give Pearson and power 3
[by their laws](unbalanced-transport.md#a-divergence-given-by-its-law).
Expand \((1 - q/3)^3\) in increasing powers of \(q\). A zero exponential
rate leaves just that polynomial. KL is available directly as `deblais.KL`.

```python
pearson = deblais.ExpSumDivergence({0: [1, -1]}, 0.03)
power3 = deblais.ExpSumDivergence({0: [1, -1, 1/3, -1/27]}, 0.03)
plan = deblais.unbalanced.solve(x, y, masses, masses, power3)
```

```bash
python examples/penalty_zoo.py
python examples/penalty_zoo.py --points 100000 --penalty 0.02
```

## References

- L. A. Caffarelli, R. J. McCann. *Free boundaries in optimal transport
  and Monge-Ampère obstacle problems.* Annals of Mathematics 171(2),
  pp. 673-730, 2010.
  [doi:10.4007/annals.2010.171.673](https://doi.org/10.4007/annals.2010.171.673)
- A. Figalli. *The optimal partial transport problem.* Archive for Rational
  Mechanics and Analysis 195(2), pp. 533-560, 2010.
  [doi:10.1007/s00205-008-0212-7](https://doi.org/10.1007/s00205-008-0212-7)
- Y. Balaji, R. Chellappa, S. Feizi. *Robust optimal transport with
  applications in generative modeling and domain adaptation.* NeurIPS 2020.
  [arXiv:2010.05862](https://arxiv.org/abs/2010.05862)
- N. Cressie, T. R. C. Read. *Multinomial goodness-of-fit tests.* Journal
  of the Royal Statistical Society B 46(3), pp. 440-464, 1984.
  [doi:10.1111/j.2517-6161.1984.tb01318.x](https://doi.org/10.1111/j.2517-6161.1984.tb01318.x)
- M. Liero, A. Mielke, G. Savaré. *Optimal entropy-transport problems
  and a new Hellinger-Kantorovich distance between positive measures.*
  Inventiones mathematicae 211(3), pp. 969-1117, 2018.
  [doi:10.1007/s00222-017-0759-8](https://doi.org/10.1007/s00222-017-0759-8)
- L. Chizat, G. Peyré, B. Schmitzer, F.-X. Vialard. *Scaling algorithms
  for unbalanced optimal transport problems.* Mathematics of Computation
  87(314), pp. 2563-2609, 2018.
  [doi:10.1090/mcom/3303](https://doi.org/10.1090/mcom/3303)
