# Tracking particles that appear and vanish

[`particle_tracking.py`](https://github.com/keckj/deblais/blob/main/examples/particle_tracking.py)
links the detections of 2 000 particles through 12 frames of a flow with two
vortices. Between two frames some particles leave the field of view, new
ones come in, and the detector misses 4 % of them. A particle without a
counterpart must stay alone.

The number of links is not known, but their price is: a link is worth making
while it costs less than the square of the largest displacement that is
allowed. [Unbalanced transport](unbalanced-transport.md) with a
[total variation penalty](unbalanced-transport.md#three-penalties) and unit masses
takes this price. Each detection left alone pays half of it, so a link is
made while its squared displacement is below the square of the largest one,
and the links minimize the total squared displacement:

```python
plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(reach**2 / 2), options=deblais.Options(flows="integer"))
```

Trackers based on linear assignment give each particle a fixed cost to stay
alone ([Jaqaman et al., *Nature Methods* 5, 2008](https://doi.org/10.1038/nmeth.1237)):
the penalty plays that
role here.

![The tracks of the particles in two vortices with the last births and deaths, and the wrong and missed links against the largest displacement of a link](examples/particle-tracking.png)

Of the 19 535 links of the simulation, unbalanced transport misses 709 and
makes 886 wrong ones. The usual greedy rule, the closest pairs first, with
the same largest displacement, misses 2 441 and makes 2 317 wrong ones. The
curve on the right repeats the comparison on the first two frames for other
largest displacements: unbalanced transport makes the fewest errors at the
value used for the tracks, and the greedy rule never comes close.
The eleven pairs of frames take 0.4 second with 4 threads, both methods
included.

The [interactive demo](two-vortices.md) plays 48 frames of this flow, with
the links of both rules for 33 largest displacements.

```bash
python examples/particle_tracking.py
python examples/particle_tracking.py --n 5000 --frames 20
python examples/particle_tracking.py --frames 48 --demo docs/demo/particle-tracking  # the data of the demo
```
