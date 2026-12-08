# Tracking particles that appear and vanish

[`particle_tracking.py`](https://github.com/keckj/deblais/blob/main/examples/particle_tracking.py)
links the detections of 2 000 particles through 12 frames of a flow with two
vortices. Between two frames some particles leave the field of view, new
ones come in, and the detector misses 4 % of them. A particle without a
counterpart must stay alone, so the linking is a
[partial assignment](partial-transport.md): unit
capacities, and \(m\) pairs of least total squared displacement.

The number of links is not known, but their price is: a link is worth making
while it costs less than the square of the largest displacement that is
allowed. The optimal cost is a convex function of \(m\), so the price of the
\(m\)-th link grows with \(m\). It is the multiplier `plan.potential_mass`
of a plan that ships \(m - 1/2\), and a bisection finds the last link that
is worth its price. Trackers based on linear assignment give each particle
a fixed cost to stay alone (Jaqaman et al., *Nature Methods* 5, 2008): the
multiplier plays that role here.

![The tracks of the particles in two vortices with the last births and deaths, and the displacement of the m-th link against the number of links](examples/particle-tracking.png)

Of the 19 535 links of the simulation, the partial assignment misses 709 and
makes 886 wrong ones. The usual greedy rule, the closest pairs first, with
the same largest displacement, misses 2 441 and makes 2 317 wrong ones. The
curve on the right shows why a price works: the displacement of the next
link rises sharply once the particles that are in both frames are linked.
The eleven pairs of frames take 3 seconds on a laptop with 8 cores, the
bisections included.

```bash
python examples/particle_tracking.py
python examples/particle_tracking.py --n 5000 --frames 20
```
