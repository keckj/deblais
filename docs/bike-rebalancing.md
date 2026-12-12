# Rebalancing bike stations

[`bike_rebalancing.py`](https://github.com/keckj/deblais/blob/main/examples/bike_rebalancing.py)
plans the night of a bike sharing network. At the end of the day the 1,200
stations of a city are out of balance: commuters rode in to the centre and
did not all ride back. 520 stations hold 1,694 bikes too many, and 473
stations miss 960 bikes, most of them in the outskirts. Overnight a crew
takes bikes from the full stations to the empty ones. It can move 500
bikes, about half of what is missing.

The crew has to choose which stations to empty, which to serve, and with
which bikes. A [partial transport](partial-transport.md) with the amount
\(m = 500\) makes that choice: it moves 500 whole bikes with the least total
distance, in bikes times kilometres (`p=1`):

```python
plan = deblais.solve(full, empty, surplus, shortage, mass=500, p=1, options=deblais.Options(flows="integer"))
plan.potential_mass  # the marginal price of a bike, in km
```

![Bikes moved overnight from the full stations of a city centre to the empty ones of its outskirts, and the work against the number of bikes moved, with its slope tonight](examples/bike-rebalancing.png)

The plan moves the 500 bikes in 374 trips between two stations, 0.85 km on
average: 275 stations are served in full, 3 in part, and 195, most of them
in the outskirts, wait for another night. On the map a ring is what a
station misses and its disc what it gets tonight. The multiplier
`plan.potential_mass` is the marginal price of a bike, 2.05 km: one more
bike in the van costs about that many more kilometres. It is the slope of
the work at 500 bikes, not the length of a route: the longest route of the
plan is 1.98 km. The curve on the right answers for other capacities, one
solve each. The work grows faster than the number of bikes: moving all
960 missing bikes costs 1,779 bike-km, four times tonight's work for twice
the bikes. A solve takes less than 0.1 second, and the 21 solves of the
script 0.3 second with 4 threads.

The amount is the right input here because the capacity of the crew is known,
not the price of a bike left out of place. When the price is known instead,
[unbalanced transport](unbalanced-transport.md) chooses the amount, as in
the [cut and fill](cut-and-fill.md) example.

```bash
python examples/bike_rebalancing.py --threads 4
python examples/bike_rebalancing.py --bikes 800 --stations 2000
```
