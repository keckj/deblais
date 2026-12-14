# Dispatching rides

[`ride_dispatch.py`](https://github.com/keckj/deblais/blob/main/examples/ride_dispatch.py)
dispatches the free drivers of a ride hailing service to waiting requests,
at rush hour in a city 20 km across. Most of the 3,000 free drivers wait
downtown, and most of the 3,600 requests come from two other districts. Each ride earns a margin, and the
empty drive to the rider costs per kilometre: here a pickup of 3 km costs
the margin of a ride. The service does not have to serve every request or
use every driver.

[Unbalanced transport](unbalanced-transport.md) with a
[total variation penalty](unbalanced-transport.md#penalties-at-a-glance) and unit
masses takes this price: each idle driver and each waiting request pays half
of it, and the cost is the pickup distance (`p=1`). No pickup is longer
than 3 km, and the plan earns the most: counted in kilometres of pickup, a
ride earns 3 km, and the plan maximizes 3 times the rides less the pickups.

```python
plan = deblais.unbalanced.solve(drivers, riders, a, b, deblais.TV(3 / 2), p=1, options=deblais.Options(flows="integer"))
```

![Drivers sent to the requests of a city at rush hour, and the extra margin of the optimal dispatch over the nearest driver first](examples/ride-dispatch.png)

The plan makes 2,497 rides, with pickups of 0.34 km on average. The usual
rule, where each request in turn, in a random order, takes the nearest free
driver within 3 km, makes 2,571 rides but with pickups of 0.65 km: it never
takes back a driver it sent far, and 149 of its pickups are longer than
2.5 km, against one for the plan. The margins less the pickups come to
6,630 km for the plan and 6,032 km for the rule: the plan earns 10% more.
The curve on the right repeats the comparison for other margins, one solve
each, with the same order of the requests: the plan earns about 8% to 17%
more, most when the margin is thin and a long pickup is a loss. A solve
takes 0.1 second with 8 threads.

```bash
python examples/ride_dispatch.py --threads 8
python examples/ride_dispatch.py --drivers 20000 --riders 24000
```
