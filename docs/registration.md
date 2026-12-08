# Registration with clutter

[`registration.py`](https://github.com/keckj/deblais/blob/main/examples/registration.py)
places a model, 1 500 points on the outline of a letter, on a scan of the
same letter. The scan was taken from another position, a third of the letter
is hidden, and the scan holds 292 points that belong to nothing. The loop is
the usual one: match the points of the model with points of the scan, move
the model by the rotation and the translation that best fit the matched
pairs, and repeat.

With balanced transport as the matching, every point of the model must go
somewhere and every point of the scan must be served: the hidden part and
the clutter pull the model away. A [partial assignment](partial-transport.md), with unit capacities
and an integer amount, matches 750 pairs only. The solver chooses them, and
the points it leaves alone are the hidden part of the model and the clutter
of the scan.

![A letter R and a rotated scan of a part of it among clutter, the pose found with balanced transport and the pose found with partial transport](examples/registration.png)

The pose is recovered within 0.05 degree, and 4 of the 750 pairs end on
clutter. Balanced transport ends 152 degrees away. The loop only finds the
closest pose, so both matchings go through the same search: 90 starting
poses on 200 points, then the best four on all the points, and the pose of
least matching cost is kept. This search is a heuristic, and a shape with
parallel strokes can still slide along them. It takes 4 seconds with partial
transport, on a laptop with 8 cores.

```bash
python examples/registration.py
python examples/registration.py --text G --angle 60 --clutter 0.6
```
