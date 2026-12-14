# Tracking particles that appear and vanish

[`particle_tracking.py`](https://github.com/keckj/deblais/blob/main/examples/particle_tracking.py)
links the detections of 2,000 particles through 12 frames of a flow with two
vortices, in the unit square. Between two frames some particles leave the
field of view and 4% vanish at random, new ones come in anywhere, and the
detector misses 4% of the particles of each frame. A detection without a
counterpart must stay unlinked.

The number of links is not known, but their price is.
[Unbalanced transport](unbalanced-transport.md) with a
[total variation penalty](unbalanced-transport.md#penalties-at-a-glance) and unit
masses `a` and `b` takes this price: each unlinked detection pays
\(d^2/2\), and the links minimize their total squared displacement plus
these penalties, each detection in one link at most. A link longer than the
largest displacement \(d\), `reach = 0.015` here, costs more than two
unlinked detections and is never made:

```python
plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(reach**2 / 2), options=deblais.Options(flows="integer"))
```

Trackers based on linear assignment can give a detection a cost for staying
unlinked
([Jaqaman et al., *Nature Methods* 5, 2008](https://doi.org/10.1038/nmeth.1237)):
here that cost is fixed at \(d^2/2\).

![The tracks of the particles in two vortices, colored by frame, with the detections left unlinked between the last two frames, and the wrong links and the wrong plus missed links against the largest displacement of a link](examples/particle-tracking.png)

A wrong link joins two different particles, and a missed link is a particle
seen in both frames that is not linked to itself. Of the 19,535 links of the
simulation, unbalanced transport misses 709 and makes 886 wrong ones. The
usual greedy rule, closest pairs first, with the same largest displacement,
misses 2,441 and makes 2,317 wrong ones. The curve on the right repeats the
comparison on the first two frames for other largest displacements:
unbalanced transport makes the fewest errors at the value used for the
tracks, less than half those of the greedy rule. With a very short \(d\)
both rules miss the fast particles, and with a long one the greedy
rule makes fewer errors. The eleven pairs of frames take 0.4 second with 4
threads, both methods included.

The [interactive demo](two-vortices.md) plays 48 frames of this flow, with
the links of both rules for 33 largest displacements.

```bash
python examples/particle_tracking.py --threads 4
python examples/particle_tracking.py --n 5000 --frames 20
python examples/particle_tracking.py --frames 48 --demo docs/demo/particle-tracking  # the data of the demo
```
