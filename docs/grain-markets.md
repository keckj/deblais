# Prices between farms and towns

[`grain_markets.py`](https://github.com/keckj/deblais/blob/main/examples/grain_markets.py)
finds the prices of a grain over a country. 20 000 farms
spread over 500 km sell to the 20 000 households of twelve towns. At a
reference price of 200 euros per tonne each farm would grow one tonne and
each household would buy one. But the grain pays its freight, 0.4 euro per
tonne and per kilometre in a straight line, so the price cannot be the same
everywhere: a town pays more than the farms that feed it, by the freight
between them. A farm that is paid less grows less, a household that pays
more buys less, each along a straight line, its supply or its demand curve.

The prices where every market clears solve an
[unbalanced transport](unbalanced-transport.md) with a
[quadratic penalty](unbalanced-transport.md#three-penalties)
([Samuelson, 1952](#references);
[Takayama and Judge, 1964](https://doi.org/10.2307/1910175)). The cost is
the freight, the masses are the tonnes at the reference price, and the
penalty of each side is the inverse of the slope of its curve: the price
change that takes one tonne off. Here a farm grows nothing 67 euros under
the reference, and a household would buy nothing 400 euros above. The
potentials are the prices, counted from the reference: a farm is paid
\(200 - f_i\), a household pays \(200 + g_j\).

```python
plan = deblais.unbalanced.solve(
    0.4 * farms, 0.4 * households,           # kilometres times the freight: euros per tonne
    np.ones(n), np.ones(n),                  # tonnes at the reference price
    deblais.L2(200 / 3), deblais.L2(400),    # the farms, then the households
    p=1)
farm_price, town_price = 200 - plan.f, 200 + plan.g
```

The two penalties give [one penalty per side](unbalanced-transport.md#one-penalty-per-side),
the farms then the households.

![The price at each farm and in each town, the shipments from the farms to the towns, and the price paid to a farm against its distance to its town](examples/markets.png)

The towns pay 219 to 259 euros and the farms that sell receive 133 to 258.
Each town draws a basin around it. On a route that ships, the two prices
differ by the freight exactly, so inside a basin the price falls with the
distance at the rate of the freight: one band per town on the right, all of
the same slope. The quadratic penalty is the one of a straight curve, and
a straight curve reaches zero: under 133 euros a farm grows nothing. The 824 farms of
the north-east, too far from any town, stop growing, where a
Kullback-Leibler penalty would have left each of them a small crop. In all
17 952 tonnes are sold instead of 20 000, over 39 172 routes and 78 km on
average.

The plan is exact, with its dual certificate. The solve takes
4.5 seconds with 8 threads.

```bash
python examples/grain_markets.py
python examples/grain_markets.py --farms 50000 --freight 0.2
```

## References

- P. A. Samuelson. *Spatial price equilibrium and linear programming.*
  American Economic Review 42(3), pp. 283-303, 1952.
- T. Takayama, G. G. Judge. *Equilibrium among spatially separated
  markets: a reformulation.* Econometrica 32(4), pp. 510-524, 1964.
  [doi:10.2307/1910175](https://doi.org/10.2307/1910175).
