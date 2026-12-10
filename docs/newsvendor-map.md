# Stocks under random demand

!!! warning "Experimental"

    The penalty of this page goes through `penalty=`, a part of the
    interface that may change in a later version.

[`newsvendor_map.py`](https://github.com/keckj/deblais/blob/main/examples/newsvendor_map.py)
shares the stock of five warehouses between the shops of a country. No
shop knows what it will sell. A unit left on the shelf costs \(h\), a sale
missed costs \(p\), and the shop that receives \(s\) units for a demand
\(d\) expects to pay

\[
D(s) = h\, \mathbb E\,(s - d)^+ + p\, \mathbb E\,(d - s)^+ .
\]

This is the newsvendor of
[Arrow, Harris and Marschak (1951)](https://doi.org/10.2307/1906813), who
orders the papers of the day before knowing how many will sell. Alone,
with a unit that costs \(c\), the shop orders up to the level that the
demand exceeds with the chance \((h + c) / (h + p)\). Here the shops are
not alone: the stock is where it is, a unit pays the way from its
warehouse, and what one shop receives another does not.

The demand of the shop \(j\) has the mean \(b_j\) and the spread
\(\sigma_j\), which grows like \(\sqrt{b_j}\): a large shop is surer of
its sales, in proportion, than a small one. When the demand follows the
law of Student with two degrees of freedom, the expected cost has a
closed form,

\[
D(s \mid b) = \frac{h + p}{2} \left( \sqrt{\sigma^2 + (s - b)^2} + (s - b) \right) - p\, (s - b) .
\]

With \(\sigma = 0\) it is the pinball loss of
[Koenker and Bassett (1978)](https://doi.org/10.2307/1913643), whose
minimum is a quantile: \(h\) for each unit above the demand, \(p\) for
each unit below. The spread rounds its kink. The warehouses \(x_i\) hold
the stocks \(a_i\) and ship all of it, and the plan of least expected
cost is an [unbalanced transport](unbalanced-transport.md) whose sources
are fixed:

\[
\min_{P \ge 0} \; \sum_{ij} P_{ij}\, |x_i - y_j| + \sum_j D(s_j \mid b_j),
\qquad P \mathbf 1 = a, \quad s = P^\top \mathbf 1 .
\]

The penalty is no entropy. It is least above the mean of the shop, at the
level of the newsvendor, and not at the mean. It grows like a line on
both sides, with the slopes \(-p\) and \(h\). It has a finite slope at
\(s = 0\), so that a shop too far for what it would sell receives
nothing. It is written as it is:

```python
h, p = 0.1, 1.0
s, b = deblais.penalty_symbols()
sigma = 0.25 * sympy.sqrt(b / shops)
cost = (h + p) / 2 * (sympy.sqrt(sigma**2 + (s - b) ** 2) + (s - b)) - p * (s - b)

plan = deblais.solve(warehouses, shops_xy, stock, b, unbalanced=(math.inf, 1.0),
                     penalty=cost, p=1, potentials=True)
```

![Two maps of 20 000 shops and five warehouses, each shop in the chance that it runs out of stock, before and after the largest warehouse loses half of its stock; that chance against the way from the warehouse, a line for each warehouse; what a unit is worth at each warehouse as the loss grows; and the expected cost by part](examples/newsvendor-map.png)

20 000 shops around 14 towns, and five warehouses that hold together
1.25 times the mean demand. Then B, the largest, loses half of its stock:

| | Way | Units left over | Sales missed | Total | Shops that run out |
| --- | --- | --- | --- | --- | --- |
| Every warehouse has its stock | 0.1059 | 0.0299 | 0.0492 | 0.1850 | 15% |
| B has lost half | 0.1063 | 0.0162 | 0.0986 | 0.2212 | 39% |

The last column is the chance that a shop runs out, on average over the
shops. The loss of B is not only the trouble of the shops that B serves.
Those of A run out with a chance of 52%, against 56% for those of B
itself, and even E, at the other end of the country, goes from 15% to
22%: the regions move, each warehouse gives up its far shops to keep
those of a neighbor, and the shortage spreads until no unit is better
placed elsewhere.

## The law of the plan

The potential \(f_i\) of a warehouse is, with the sign changed, what one
more unit there is worth: \(w_i = -f_i\) is what the expected cost of the
country loses when the warehouse \(i\) holds a unit more. At the optimum
the shop \(j\), served by the warehouse \(i\), holds the level where

\[
\Pr(d_j > s_j) = \frac{h + w_i + |x_i - y_j|}{h + p} .
\]

It is the rule of the newsvendor, where the cost of a unit is its worth
at the warehouse plus the way. The plan computes those worths: nobody
sets them. The chance of running out is therefore a line in the way, one
line for each warehouse, of slope \(1 / (h + p)\) (top right). The script
measures the distance of every served shop to its line: \(4 \cdot
10^{-11}\) at most over the 23 solves, on 20 000 shops each.

With the whole stock, a unit is worth about \(-0.03\) at every
warehouse. There is more stock than the shops would order, the
warehouses ship it all, and a unit more is a unit to place. As B loses
its stock the worths rise, and not together (bottom left): at 50% a unit
is worth 0.46 at B, 0.35 at A, 0.29 at D, and only 0.11 at C and 0.04 at
E, which are far. This is what a truck from one warehouse to another may
cost before it stops paying: at most 0.42 from E to B.

A shop receives nothing when the worth and the way exceed what its first
unit saves. None is left out while B keeps 40% of its stock, and 233 of
the 20 000 are when B is empty.

## An exact plan

The plans are exact, with their dual certificates under their own
penalty: on both maps the potentials are feasible and tight to
\(10^{-16}\). The penalty has no
[law of terms](unbalanced-transport.md#the-law-of-a-divergence), and each
plan is reached through a sequence of quadratic problems. The slope of
the penalty has a limit, \(h\), that no load reaches: a shop that takes
the excess of a warehouse comes close to it, where the load that a price
asks for grows without bound. The solve bounds it from the stock that
exists. The 23 solves take between 0.2 and 1.3 seconds each on four
threads.

The same model with a logistic demand has the penalty
\(\sigma \log(1 + e^{(s - b) / \sigma})\), whose exponential overflows
far above the mean. Past that load the formula has no value, and the
solve reads a ceiling there: write such a penalty in a form that has a
value wherever a load may go.

```bash
python examples/newsvendor_map.py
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
