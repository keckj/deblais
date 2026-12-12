# Stocks under random demand

[`newsvendor_map.py`](https://github.com/keckj/deblais/blob/main/examples/newsvendor_map.py)
shares the stock of five warehouses among the shops of a country. No shop
knows what it will sell. A unit left on the shelf costs \(h\), a missed
sale costs \(p\), and a shop that receives \(s\) units for a demand \(d\)
expects to pay

\[
D(s) = h\, \mathbb E\,(s - d)^+ + p\, \mathbb E\,(d - s)^+ ,
\qquad z^+ = \max(z, 0) .
\]

This is the newsvendor of
[Arrow, Harris and Marschak (1951)](https://doi.org/10.2307/1906813), who
orders the day's papers before knowing how many will sell. Alone, with a
unit that costs \(c\) and a demand of continuous law, the shop orders up
to the level that the demand exceeds with probability
\((h + c) / (h + p)\), if that level is positive. If the first unit saves
less than it costs, \(c \ge -D'(0)\), the shop orders nothing. Here the shops are not
alone: the stock is where it is, a unit pays the way from its warehouse,
and what one shop receives another does not.

The demand of the shop \(j\) has the mean \(b_j\) and the spread
\(\sigma_j\), which grows like \(\sqrt{b_j}\): in proportion, a large shop
is surer of its sales than a small one. When the demand is
\(d = b + (\sigma / \sqrt 2)\, T_2\), where \(T_2\) follows a Student law
with two degrees of freedom, the chance of running out and the expected
cost have closed forms,

\[
\Pr(d > s) = \frac12 \left( 1 - \frac{s - b}{\sqrt{\sigma^2 + (s - b)^2}} \right),
\qquad
D(s \mid b) = \frac{h + p}{2} \left( \sqrt{\sigma^2 + (s - b)^2} + (s - b) \right) - p\, (s - b) .
\]

Such a demand has the mean \(b\) and no finite variance: \(\sigma\) is a
spread, not a standard deviation. It is also negative with a small
probability, \(\tfrac12 (1 - b / \sqrt{b^2 + \sigma^2})\), about 1.5% for a
shop of mean size here. Replacing \(d\) by \(\max(d, 0)\), with the same
\(b\) and \(\sigma\), would change the cost of each shop by a constant, and
neither the plan nor the probabilities below.

With \(\sigma = 0\) it is the pinball loss of
[Koenker and Bassett (1978)](https://doi.org/10.2307/1913643), whose
minimum is a quantile: \(h\) for each unit above the demand, \(p\) for
each unit below. The spread rounds its kink. The warehouses \(x_i\) hold
the stocks \(a_i\) and ship all of it, and the plan of least expected cost
is an [unbalanced transport](unbalanced-transport.md) whose sources are
fixed:

\[
\min_{P \ge 0} \; \sum_{ij} P_{ij}\, |x_i - y_j| + \sum_j D(s_j \mid b_j),
\qquad P \mathbf 1 = a, \quad s = P^\top \mathbf 1 .
\]

The penalty is not an entropy. It is least at the level of the newsvendor,
not at the mean of the shop: above the mean here, since a missed sale costs
more than a unit left over. It is strictly convex, with tails that tend to
straight lines of slopes \(-p\) and \(h\). Its slope at \(s = 0\) is finite, so a shop too
far away for what it would sell receives nothing. It is written as it is:

```python
h, p = 0.1, 1.0
s, mean = deblais.penalty_symbols()     # symbols, not to be mixed up with the demands b
sigma = 0.25 * symox.sqrt(mean / shops)
cost = (h + p) / 2 * (symox.sqrt(sigma**2 + (s - mean) ** 2) + (s - mean)) - p * (s - mean)

plan = deblais.unbalanced.solve(warehouses, shops_xy, stock, b,
                                deblais.Fixed(),                # the stock of the warehouses is shipped whole
                                deblais.Divergence(cost, 1.0),  # each shop pays for its unsold and its missed sales
                                p=1)
```

![Two maps of 20,000 shops and five warehouses, each shop drawn with an area that grows with its mean demand and in the chance that it runs out of stock, before and after the largest warehouse loses half of its stock; that chance against the way from the warehouse, a line for each warehouse; what a unit is worth at each warehouse as the loss grows; and the expected cost by part](examples/newsvendor-map.png)

The country has 20,000 shops around 14 towns, and five warehouses that
together hold 1.25 times the mean demand. Then B, the largest, loses half
of its stock:

| | Way | Cost of the units left over | Cost of the sales missed | Total | Shops that run out |
| --- | --- | --- | --- | --- | --- |
| Every warehouse has its stock | 0.1059 | 0.0299 | 0.0492 | 0.1850 | 15% |
| B has lost half | 0.1063 | 0.0162 | 0.0986 | 0.2212 | 39% |

The costs are expected costs: 0.0299 is \(h\) times about 0.3 units left
over. The last column is the probability that a shop runs out, averaged
over the shops weighted by their mean demand. On the maps the area of a
shop grows with its mean demand, and the colored part of each warehouse is
the share of its own stock that it keeps. A shop served by two warehouses
is counted with the one that sends it the most. The loss of B does not only hurt the
shops that B serves. Those of A run out with a probability of 52%, against
56% for those of B itself, and even E, at the other end of the country,
goes from 15% to 22%. The regions shift: each warehouse gives up its far
shops to keep those of a neighbor, and the shortage spreads until no unit
is better placed elsewhere.

## The law of the plan

The potential \(f_i\) of a warehouse is, with its sign changed, what one
more unit there is worth: \(w_i = -f_i\) is what the least expected cost of
the country loses per unit of stock added at the warehouse \(i\), for a
small addition. The slope of the penalty is
\(D_j'(s_j) = h - (h + p) \Pr(d_j > s_j)\), the potential of the shop is
\(g_j = -D_j'(s_j)\), and on a route that carries mass
\(g_j = |x_i - y_j| - f_i = |x_i - y_j| + w_i\). At the optimum the shop
\(j\), served by the warehouse \(i\), therefore holds the level where

\[
\Pr(d_j > s_j) = \frac{h + w_i + |x_i - y_j|}{h + p} .
\]

It is the rule of the newsvendor, where the cost of a unit is its worth at
the warehouse plus the way. The plan computes those worths: nobody sets
them. The probability of running out is therefore linear in the way, one
line per warehouse, of slope \(1 / (h + p)\) (top right). The script
measures, for every served shop, the gap between its chance of running out
and the one its potential gives: \(4 \cdot 10^{-11}\) at most over the 23
solves, on 20,000 shops each. With the tightness of the routes, checked
apart, this puts every served shop on its line.

With the whole stock, a unit is worth between about \(-0.031\) and
\(-0.016\) at the warehouses. There is more stock than the shops would order
if each bought at the cost of the way from its closest warehouse, the
warehouses ship it all, and one more unit is one more unit to place. As B loses its stock the
worths rise, but not together (bottom left): at 50% a unit is worth 0.46 at
B and only 0.04 at E, which is far. This difference is what a truck from
one warehouse to another may cost per unit carried before it stops paying:
at most 0.42 from E to B. It holds for the first units only, since the
worths move with the stocks.

A shop receives nothing when the worth plus the way exceeds what its first
unit saves. No shop is left out while B keeps 40% of its stock, and 233 of
the 20,000 are when B is empty.

## An exact plan

The plans solve the problem as written, with no regularization, to the
tolerances of their dual certificates: on both maps the potentials are
feasible and tight to \(10^{-16}\), and the loads follow the slope of the
penalty to the \(4 \cdot 10^{-11}\) of the lines above. Each plan is
reached through a
[sequence of quadratic problems](unbalanced-transport.md#how-a-divergence-is-solved).
The slope of the penalty has a limit, \(h\), that no load reaches. With a
large excess of stock, a shop that takes the excess of a warehouse would
come close to it, where the load asked for by a price grows without bound.
No shop can receive more than the stock that exists, and the solve builds
from that stock a finite bound on the loads it tries. Here the largest
slope stays near 0.03. The 21 solves of the sweep take between 0.2 and 1.3
seconds each on four threads.

The same model with a logistic demand of scale \(\sigma\) has the
penalty

\[
D(s \mid b) = (h + p)\, \sigma \log\left(1 + e^{z / \sigma}\right) - p\, z,
\qquad z = s - b ,
\]

whose exponential overflows far above the mean. Past that load the formula
has no value, and the solve sees a ceiling there that the model does not
have: the overflow is a failure of the formula, not a capacity of the shop.
Write such a penalty in a form that has a value wherever a load may go,
here

\[
D(s \mid b) = h\, z^+ + p\, (-z)^+ + (h + p)\, \sigma \log\left(1 + e^{-|z| / \sigma}\right) .
\]

```bash
python examples/newsvendor_map.py --threads 4
python examples/newsvendor_map.py --shops 100000 --lost 0.8
```

## References

- K. J. Arrow, T. Harris, J. Marschak. *Optimal inventory policy.*
  Econometrica 19(3), pp. 250-272, 1951.
  [doi:10.2307/1906813](https://doi.org/10.2307/1906813). The stock to
  hold against a random demand, and the level that it exceeds with a
  chance set by the two costs.
- R. Koenker, G. Bassett. *Regression quantiles.* Econometrica 46(1),
  pp. 33-50, 1978.
  [doi:10.2307/1913643](https://doi.org/10.2307/1913643). The pinball
  loss, whose minimum is a quantile.
- A. C. Williams. *A stochastic transportation problem.* Operations
  Research 11(5), pp. 759-770, 1963.
  [doi:10.1287/opre.11.5.759](https://doi.org/10.1287/opre.11.5.759).
  Several supply points and shops of random demand, with the expected
  costs of the units left over and of the sales missed: the convex
  program of this page.
- K. Holmberg. *Efficient decomposition and linearization methods for
  the stochastic transportation problem.* Computational Optimization and
  Applications 4(4), pp. 293-316, 1995.
  [doi:10.1007/BF01300860](https://doi.org/10.1007/BF01300860). Methods
  for that program.
- N.-P. Chung, J. Han, B. Li, Z. Li. *Unbalanced optimal total variation
  transport: a theoretical approach to spatial resource allocation
  problems.* Advances in Neural Information Processing Systems 38,
  pp. 57517-57549, 2025.
  [doi:10.52202/085713-1723](https://doi.org/10.52202/085713-1723). The
  unbalanced transport read as an allocation of resources, with the two
  costs of the newsvendor as a penalty in two lines.
