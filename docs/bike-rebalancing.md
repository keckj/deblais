# Rebalancing bike stations

[`bike_rebalancing.py`](https://github.com/keckj/deblais/blob/main/examples/bike_rebalancing.py)
plans the night of a bike sharing network. At the end of the day the 1 200
stations of a city are out of balance: commuters rode in to the centre and
did not all ride back. 520 stations hold 1 694 bikes too many, and 473
stations miss 960 bikes, most of them in the outskirts. Overnight a crew
takes bikes from the full stations to the empty ones, and it can move 500
bikes, about half of what is missing.

The crew has to choose which stations to empty, which to serve, and with
which bikes. A [partial transport](partial-transport.md) with the amount
\(m = 500\) makes that choice: it moves 500 bikes with the least total
distance, the bikes times the kilometres (`p=1`), in whole bikes:

```python
plan = deblais.solve(full, empty, surplus, shortage, mass=500, p=1, options=deblais.Options(flows="integer"))
plan.potential_mass  # the distance of the last bike, in km
```

![Bikes moved overnight from the full stations of a city centre to the empty ones of its outskirts, and the work against the number of bikes moved](examples/bike-rebalancing.png)

The plan moves the 500 bikes in 374 trips between two stations, 0.85 km on
average: 275 stations are served in full, 3 in part, and the 195 farthest
ones wait for another night. The multiplier `plan.potential_mass` is the
distance of the last bike, 2.05 km: one more bike in the van costs that many
more kilometres. The curve on the right gives the answer for other crews,
one solve each. The work grows faster than the number of bikes, and moving
all 960 missing bikes costs 1 779 bike-km, four times the work of tonight
for twice the bikes. A solve takes less than 0.1 second, and the 21 of the
script 0.3 second with 4 threads.

The amount is the right input here because the crew is known, not the
price of a bike left out of place. When the price is known instead,
[unbalanced transport](unbalanced-transport.md) chooses the amount, as in
the [cut and fill](cut-and-fill.md) example.

```bash
python examples/bike_rebalancing.py
python examples/bike_rebalancing.py --bikes 800 --stations 2000
```
