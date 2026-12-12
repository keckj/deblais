# Leaving the concert

The lights come on over 14,000 people in an arena. Around it, seventeen stops
(metro, tram, bus, rail, ferry, car parks) hold 12,000 seats between them.
Nobody has to ride: a person may walk home, and a stop may leave with empty
seats. With \(x_i\) the people, of mass 1 each, and \(y_j\) the stops, of mass
\(b_j\) their seats, deblais solves

\[
\min_{P \ge 0} \; \sum_{i,j} P_{ij} \, |x_i - y_j|^2
\; + \; D_s(r \mid 1) \; + \; D_t(c \mid b),
\qquad r_i = \sum_j P_{ij}, \quad c_j = \sum_i P_{ij} ,
\]

where \(r_i\) is the mass that leaves person \(i\), \(c_j\) the load of stop
\(j\), and the two penalties price what each side keeps. Lengths are in km.

<iframe src="../demo/concert-exit/?embed" title="Leaving the concert, interactive map"
        style="display: block; width: 100%; aspect-ratio: 4 / 3; border: 0; border-radius: 4px"></iframe>

Choose a penalty and a weight, then play the walk or drag the time.
[Open the map in full screen](demo/concert-exit/index.html): it also shows the
load of every stop against its seats, and hovering over a stop shows its crowd
alone.

## Three penalties, three crowds

All plans are exact: the two clouds are finite, and every plan is checked
against the optimality conditions of its penalty. With \(f_i\) and \(g_j\) the
potentials of the people and of the stops, \(f_i + g_j = |x_i - y_j|^2\) on
every pair that the plan uses, and each penalty ties what a side keeps to its
potential.

**Total variation**, `deblais.TV(w)` on both sides. The potentials stay
within \(\pm w\), so a pair is used only when \(|x_i - y_j|^2 \le 2w\): nobody
walks farther than \(\sqrt{2w}\) km, 707 m at \(w = 0.25\). Each person
either rides or walks home, and no stop takes more riders than it has seats.

**Kullback-Leibler**, `deblais.KL(w)` on both sides. Here
\(r_i = e^{-f_i / w}\) and \(c_j = b_j \, e^{-g_j / w}\): each person rides
for a share, each stop fills for a share, and the shares fade with distance
instead of stopping at a threshold. A stop in demand overflows its seats by a
percentage.

**Quadratic**, `deblais.L2(w)` on the people and `deblais.L2(w / max(b))` on
the stops. Here \(r_i = \max(1 - f_i / w,\, 0)\) and
\(c_j = \max(b_j - g_j \max(b) / w,\, 0)\). The quadratic penalty counts
heads: a stop pays for the number of riders it is off by, whatever its size.
With the weight of a person divided by the seats of the largest stop, that
stop left empty costs as much as its 2,400 riders walking home. A stop in
demand then takes extra riders in absolute numbers: several times its seats
for a small stop by the doors, few for a large one.

| Penalty | Weight | Ride | Walk home | Empty seats | Over capacity | Fullest stop |
| --- | --- | --- | --- | --- | --- | --- |
| TV | 0.25 | 7,946 | 6,054 | 4,054 | 0 | 100% |
| KL | 0.25 | 6,841 | 7,159 | 5,739 | 635 | South Gate, 184% |
| L2 | 0.25 | 4,875 | 9,125 | 8,384 | 1,271 | South Gate, 298% |
| TV | 1 | 12,000 | 2,000 | 0 | 0 | 100% |
| KL | 1 | 10,518 | 3,482 | 2,064 | 633 | South Gate, 142% |
| L2 | 1 | 10,278 | 3,722 | 4,044 | 2,333 | Backstage, 326% |

Under the Kullback-Leibler and quadratic penalties nothing caps \(r_i\) at 1:
a person next to a stop that is far from full can ship a little more than
their own mass. Over the 24 plans this excess is 68 people at most, less than
0.5% of the crowd. The table and the page count each person as one rider at
most, \(\min(r_i, 1)\), and as walking home for \(\max(1 - r_i, 0)\); the
excess still reaches the stops, and the page gives its largest value.

## The code

```python
import numpy as np
import deblais

# x: the people, (n, 2); y: the stops, (m, 2); a: ones; b: the seats
plan = deblais.unbalanced.solve(x, y, a, b, deblais.TV(w))
plan = deblais.unbalanced.solve(x, y, a, b, deblais.KL(w))
plan = deblais.unbalanced.solve(x, y, a, b, deblais.L2(w), deblais.L2(w / b.max()))

r = np.bincount(plan.source, plan.mass, len(x))       # what leaves each person
load = np.bincount(plan.target, plan.mass, len(y))    # what reaches each stop
riders = np.minimum(r, 1).sum()
walk_home = np.maximum(1 - r, 0).sum()
```

One penalty applies to both sides; a second one, when given, applies to the
stops. [Unbalanced transport](unbalanced-transport.md) describes the three
penalties and what a plan holds.

## What the page draws

Each dot is a person, in the colour of the stop they walk to, brighter when
they ride for a larger share; the people who walk home stay behind in grey.
All walk at the same speed along straight lines and vanish on arrival. The
area of the ring of a stop shows its seats, the area of its disc its riders,
and the riders beyond the seats are drawn in pink. Eight colours cannot tell
seventeen stops apart, so the stops are labelled and a stop under the pointer
shows its crowd alone.

The 24 plans, three penalties by eight weights, take 2 s in total on four
threads. The page only plays them back.

## Reproduce it

```console
$ python examples/concert_exit.py                  # 14,000 people
$ python examples/concert_exit.py --people 4000    # quicker
```

[`examples/concert_exit.py`](https://github.com/keckj/deblais/blob/main/examples/concert_exit.py)
draws the crowd, solves the 24 plans, checks each one against the optimality
conditions of its penalty, and writes the data of the page.
