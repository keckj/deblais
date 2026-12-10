# A zoo of penalties

!!! warning "Experimental"

    The penalties of this page go through `penalty=`, a part of the
    interface that may change in a later version.

[`penalty_zoo.py`](https://github.com/keckj/deblais/blob/main/examples/penalty_zoo.py)
solves the same [unbalanced transport](unbalanced-transport.md) under eight
divergences and shows what each of them keeps. Two shapes of uniform
density lie apart, an ellipse and a crescent of 40 000 points each. The
plan ships what is worth shipping and gives up the rest, at the price of a
divergence \(D\) between the mass that a point keeps, \(r\), and the one it
had, \(a\):

\[
\min_{P \ge 0} \; \sum_{ij} P_{ij}\, |x_i - y_j|^2
+ \lambda \Big( \sum_i D(r_i \mid a_i) + \sum_j D(s_j \mid b_j) \Big),
\qquad r = P \mathbf 1, \quad s = P^\top \mathbf 1 .
\]

At the optimum a point of potential \(f\) keeps the fraction
\(r / a = \ell(f / \lambda)\) of its mass, where \(\ell\) is
[the law of the divergence](unbalanced-transport.md#the-law-of-a-divergence),
the inverse of its slope. The eight divergences are scaled to the same
curvature at \(r = a\): they agree on the small changes of mass, and differ
by their tails alone. With \(s = r / a\):

| Divergence | \(D(r \mid a) / a\) | Law \(\ell(q)\) | Tail |
| --- | --- | --- | --- |
| Total variation | \(\lvert s - 1 \rvert\) | 1, then 0 beyond \(q = 1\) | all or nothing |
| Pearson | \((s - 1)^2 / 2\) | \(1 - q\) | zero at \(q = 1\) |
| Power 3 | \(\tfrac94 s^{4/3} - 3 s + \tfrac34\) | \((1 - q/3)^3\) | zero at \(q = 3\) |
| Fermi-Dirac | \(\big(s \log s + (2 - s) \log(2 - s)\big) / 2\) | \(2 / (1 + e^{2q})\) | \(e^{-2q}\), and 2 at most |
| Kullback-Leibler | \(s \log s - s + 1\) | \(e^{-q}\) | \(e^{-q}\) |
| Jensen-Shannon | \(2 s \log s - 2 (1 + s) \log \tfrac{1 + s}{2}\) | \(1 / (2 e^{q/2} - 1)\) | \(e^{-q/2}\) |
| Hellinger | \(2 (\sqrt s - 1)^2\) | \(1 / (1 + q/2)^2\) | \(q^{-2}\) |
| Burg | \(s - 1 - \log s\) | \(1 / (1 + q)\) | \(q^{-1}\) |

Five of the eight are one family, the power divergences of Cressie and
Read, whose law is \((1 - q/k)^k\): Pearson for \(k = 1\), the power 3,
Kullback-Leibler as \(k\) goes to infinity, Hellinger for \(k = -2\) and
Burg for \(k = -1\). A positive \(k\) reaches zero at the price \(k\); a
negative one never does, and lets a mass go as the power \(k\) of its
price.

```python
r, a = deblais.penalty_symbols()
s = r / a
hellinger = 2 * a * (symox.sqrt(s) - 1) ** 2
burg = a * (s - 1 - symox.log(s))

plan = deblais.solve(x, y, masses, masses, unbalanced=0.03, penalty=burg)
kept = np.bincount(plan.source, plan.mass, len(x)) / masses   # the fraction that each point keeps
```

![The law of eight divergences with the points of the eight plans on them, and the fraction of its mass that each point of two shapes keeps under each divergence](examples/penalty-zoo.png)

On the left, each curve is a law and each dot a point of a plan, at its
price \(f / \lambda\) and at the fraction that it keeps, 1 500 points for
each plan: they fall on the curve of its divergence, which is the
optimality of the plan seen point by point. On the right, the tail of the law draws
the picture.

- The [total variation](partial-transport.md) keeps all or nothing: the
  mass that is shipped lies behind a free boundary, the one of
  [Caffarelli and McCann](https://doi.org/10.4007/annals.2010.171.673) and
  [Figalli](https://doi.org/10.1007/s00205-008-0212-7), and 87% of the
  points are left with nothing.
- The chi-square of Pearson, the penalty of the robust transport of
  [Balaji et al.](https://arxiv.org/abs/2010.05862), and the power
  divergences of
  [Cressie and Read](https://doi.org/10.1111/j.2517-6161.1984.tb01318.x)
  reach an exact zero at a finite price. The free boundary stays, with a
  shade in front of it: nothing is left on 86% of the points under
  Pearson, on 47% under the power 3.
- From the entropy of Fermi-Dirac on, no point is ever let go. The
  Kullback-Leibler divergence of
  [Liero, Mielke and Savaré](https://doi.org/10.1007/s00222-017-0759-8) and
  [Chizat et al.](https://doi.org/10.1090/mcom/3303) fades as an
  exponential of the price; the divergence of Jensen-Shannon, the distance
  of Hellinger and the entropy of Burg (the divergence of Itakura-Saito)
  have heavier and heavier tails. At a price of 6, a point keeps 1/403 of
  its mass under Kullback-Leibler, 1/39 under Jensen-Shannon, 1/16 under
  Hellinger and 1/7 under Burg: the far side of each shape stays in the
  plan.
- The tail on the other side counts too. A point close to the other shape
  has a negative price and takes more than its mass: 1.09 times under
  Kullback-Leibler, 1.37 under Jensen-Shannon, 1.53 under Hellinger and
  2.33 under Burg, whose law has a pole at \(q = -1\). The entropy of
  Fermi-Dirac holds a point under twice its mass at any price. Here no
  point takes more than its mass under Fermi-Dirac, Pearson and the
  power 3.

The plans ship from 0.04 (Pearson) to 0.32 (Burg) of a total mass of 1,
for the same weight \(\lambda = 0.03\) and the same curvature.

Every plan is exact, with its dual certificate under its own divergence.
The laws of Pearson, of the power 3 and of Kullback-Leibler are sums of
polynomials times exponentials: each is followed by one simplex on a
forest. The four others have no such form and are reached through four to
six quadratic problems. `--no-law` solves all of them the second way and
gives the same plans.

```bash
python examples/penalty_zoo.py
python examples/penalty_zoo.py --points 100000 --penalty 0.02
python examples/penalty_zoo.py --no-law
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
