# Queues and the price of anarchy

!!! warning "Experimental"

    The penalties of this page are `deblais.Divergence` objects, a part of
    the interface that may change in a later version.

[`queue_anarchy.py`](https://github.com/keckj/deblais/blob/main/examples/queue_anarchy.py)
sends the inhabitants of a city to a few counters, post offices or
supermarkets. Each inhabitant pays the way to a counter and the time spent
there, which grows with the crowd.
[Crippa, Jimenez and Pratelli (2009)](https://doi.org/10.1515/ACV.2009.009)
pose this choice as a transport with a penalty on what each counter
receives, and compare two plans: the optimum, which has the least total
time, and the equilibrium of
[Wardrop (1952)](https://doi.org/10.1680/ipeds.1952.11259), where each
inhabitant goes where their own time is the least. The ratio of their
total times is the price of anarchy.

Here the wait is that of a queue with one server. A counter that serves at
the rate \(\mu_j\) and receives the customers at the rate \(s_j\) keeps
each of them a time \(1 / (\mu_j - s_j)\) on average, and holds
\(s_j / (\mu_j - s_j)\) of them. Nobody is served above the rate. The
inhabitants \(x_i\) have the masses \(a_i\), of sum one, and
\(\varepsilon\) is the time between two arrivals in the city. The optimum
is an [unbalanced transport](unbalanced-transport.md) whose sources are
fixed:

\[
\min_{P \ge 0} \; \sum_{ij} P_{ij}\, |x_i - y_j| + \varepsilon \sum_j \frac{s_j}{\mu_j - s_j},
\qquad P \mathbf 1 = a, \quad s = P^\top \mathbf 1 .
\]

At the equilibrium no inhabitant gains by another counter: the plan only
uses the counters where \(|x_i - y_j| + \varepsilon / (\mu_j - s_j)\) is
the least. It is the minimum of another transport, whose penalty is the
integral of the wait:

\[
\min_{P \ge 0} \; \sum_{ij} P_{ij}\, |x_i - y_j| - \varepsilon \sum_j \log\!\left(1 - \frac{s_j}{\mu_j}\right),
\qquad P \mathbf 1 = a .
\]

Neither penalty is a divergence of the usual kind. Both are the least on
an empty counter, not at a mass of reference, and both have a wall at
\(s_j = \mu_j\). They are written as they are, on the load `s` of a
counter built for the share `b` of the demand and that serves a quarter
faster:

```python
s, b = deblais.penalty_symbols()
rate = 1.25 * b
queue = s / (rate - s)                    # the optimum: the customers that the counter holds
wait = -symox.log(1 - s / rate)           # the equilibrium: the integral of the time at the counter

best = deblais.unbalanced.solve(x, y, a, b, deblais.Fixed(), deblais.Divergence(queue, weight), p=1)
selfish = deblais.unbalanced.solve(x, y, a, b, deblais.Fixed(), deblais.Divergence(wait, weight), p=1)
```

![Three maps of a city of 30 000 inhabitants and eight counters, each inhabitant in the color of their counter: at the closest counter, at the equilibrium and at the optimum; the load of each counter in both plans; the way and the queue of an inhabitant on average; and the price of anarchy against the time between two arrivals](examples/queue-anarchy.png)

30 000 inhabitants and eight counters, two downtown (A, B), one in each
district (C to F) and two on the roads between them (G, H). At the closest
counter, A and C receive more than they can serve: their queues never
end. With \(\varepsilon = 10^{-3}\):

| Plan | Way | Queue | Total | Fullest counter | Emptiest |
| --- | --- | --- | --- | --- | --- |
| Equilibrium | 0.0982 | 0.0739 | 0.1721 | C, 95% | H, 32% |
| Optimum | 0.1071 | 0.0334 | 0.1405 | C, 85% | H, 68% |

The equilibrium takes 22% longer. Its inhabitants walk less and wait more
than twice as long: each of them counts their own wait, and not the wait
that they add to those behind them. The optimum sends the edges of the
districts to the counters of the roads, which the equilibrium leaves
more than half empty.

A toll at each counter repairs it. One more customer at the counter \(j\)
costs the others

\[
\tau_j = \varepsilon\, \frac{s_j}{(\mu_j - s_j)^2},
\]

the derivative of the first penalty less that of the second. With the
tolls of the optimum, 0.23 at C against 0.05 at H, no inhabitant gains by
another counter: the script checks it on both plans, and the largest gain
left over the 66 solves is about \(10^{-10}\).

## A large city is a partial transport

A city with more inhabitants, and counters as fast in proportion, has a
smaller \(\varepsilon\). As it goes to zero the walls remain alone, and
the optimum tends to the transport of everybody into the rates of the
counters, a [partial transport](partial-transport.md):

```python
limit = deblais.solve(x, y, a, rates, mass=1.0, p=1)
```

The queues of the optimum cost nothing at the limit. Those of the
equilibrium do. At a counter that is full the queue grows until the wait
is worth what the counter saves on the way, which is the potential \(g_j\)
of the counter in the partial transport. Those waits are paid by the
\(\mu_j\) customers of each full counter, and the price of anarchy tends
to

\[
1 + \frac{\sum_j \mu_j\, |g_j|}{\text{cost of the partial transport}} .
\]

Three counters are full at the limit, A, C and E, and the ratio is
1.1646. The equilibria solved at smaller and smaller \(\varepsilon\) go
there: 1.1642 at \(10^{-8}\) (bottom right). In between the price of
anarchy is not monotone. It is 1.0055 when the queues are all that
counts, at \(\varepsilon = 1\), where both plans fill the counters
evenly, and 1.225 at its highest, near \(10^{-3}\).

The plans are exact, with their dual certificates under their own penalty.
Each plan is reached through a
[sequence of quadratic problems](unbalanced-transport.md#how-a-divergence-is-solved),
which starts from the
partial transport when \(\varepsilon\) is small. The 66 solves take
between 0.2 and 1.8 seconds each on four threads.

```bash
python examples/queue_anarchy.py
python examples/queue_anarchy.py --inhabitants 100000 --weight 0.01
```

## References

- G. Crippa, C. Jimenez, A. Pratelli. *Optimum and equilibrium in a
  transport problem with queue penalization effect.* Advances in Calculus
  of Variations 2(3), pp. 207-246, 2009.
  [doi:10.1515/ACV.2009.009](https://doi.org/10.1515/ACV.2009.009). The
  transport to counters with a penalty for the queues, its optimum and its
  equilibrium.
- J. G. Wardrop. *Some theoretical aspects of road traffic research.*
  Proceedings of the Institution of Civil Engineers 1(3), pp. 325-362,
  1952.
  [doi:10.1680/ipeds.1952.11259](https://doi.org/10.1680/ipeds.1952.11259).
  The equilibrium where nobody gains by another route.
- T. Roughgarden, É. Tardos. *How bad is selfish routing?* Journal of the
  ACM 49(2), pp. 236-259, 2002.
  [doi:10.1145/506147.506153](https://doi.org/10.1145/506147.506153). The
  price of anarchy of an equilibrium of Wardrop.
