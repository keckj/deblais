# Registration with clutter

[`registration.py`](https://github.com/keckj/deblais/blob/main/examples/registration.py)
places a model, 1,500 points on the outline of a letter, on a scan of the
same letter. The scan holds other points of the same outline, seen from
another position and with some noise: 35% of the letter is hidden, and the
scan holds 292 points that belong to nothing. The loop is
the usual one: match the points of the model with points of the scan, move
the model by the rotation and translation that best fit the matched pairs,
and repeat.

With balanced transport as the matching, every point of the model must go
somewhere and every point of the scan must be served, so the hidden part and
the clutter pull the model away. A [partial assignment](partial-transport.md),
with unit capacities and an integer amount, matches only 750 pairs, half of
the model, fewer than the 975 points of the letter that the scan sees: the
amount is a cautious guess of the overlap. The solver chooses the pairs, and
leaves out the hidden part of the model and nearly all the clutter of the
scan.

![A letter R and a rotated scan of a part of it among clutter, the pose found with balanced transport and the pose found with partial transport](examples/registration.png)

Partial transport recovers the rotation within 0.05 degree, and 4 of the 750
pairs end on clutter. Balanced transport ends 152 degrees away. The loop
converges to a pose near its start, not always the right one, so both
matchings go through the same search: 90 starting poses on 200 points of the
model, then the four best distinct poses on all the points, keeping the pose
of least matching cost. This search is a heuristic, and a
shape with parallel strokes can still slide along them. With partial
transport it takes 4 seconds on a laptop with 8 cores.

```bash
python examples/registration.py
python examples/registration.py --text G --angle 60 --clutter 0.6
```
