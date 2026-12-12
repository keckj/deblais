# Light show

Ten thousand drones take off from a lake, draw five figures in the night sky
and land again. Every change of figure is an optimal assignment computed by deblais: with
\(x_i\) the drones and \(y_j\) the points of the next figure,

\[
\min_{\sigma \in \mathfrak{S}_n} \; \sum_{i=1}^{n} |x_i - y_{\sigma(i)}|^2 ,
\]

and every drone then flies in a straight line to \(y_{\sigma(i)}\).

<iframe src="../demo/drone-show/?embed" title="Light show, interactive 3D view"
        style="display: block; width: 100%; aspect-ratio: 16 / 10; border: 0; border-radius: 4px"></iframe>

Drag to turn, scroll (or pinch) to zoom. [Open the show in full
screen](demo/drone-show/index.html).

## No two drones ever touch

Straight paths look dangerous: thousands of drones cross the sky at once. The
optimal assignment is what keeps them apart. In an optimal assignment,
swapping the destinations of two drones \(i\) and \(j\) cannot lower the cost,
which reads

\[
\langle x_i - x_j ,\; y_{\sigma(i)} - y_{\sigma(j)} \rangle \ge 0 .
\]

All drones leave and arrive together: at time \(t\), drone \(i\) is at
\(p_i(t) = (1-t)\,x_i + t\,y_{\sigma(i)}\). Expanding the square gives

\[
|p_i(t) - p_j(t)|^2 \ge (1-t)^2 |x_i - x_j|^2 + t^2 |y_{\sigma(i)} - y_{\sigma(j)}|^2 .
\]

If the drones of every figure are at least \(D\) apart, the right-hand side is
at least \(\big((1-t)^2 + t^2\big) D^2 \ge D^2/2\): they stay at least
\(D/\sqrt{2}\) apart during every flight. The guarantee holds for any common
timing \(t(s)\), so the show can start and stop each flight smoothly.

In every figure the drones are at least \(D = 3\) m apart, so they never come
closer than 2.12 m. The viewer shows the closest pair of drones, measured over
all \(5 \times 10^7\) pairs at 41 times of every flight and interpolated in
between, next to this guarantee. Three flights reach it: two drones 3 m apart
in both figures, whose displacements are orthogonal, pass 2.12 m apart at
mid-flight.

| Flight | Solve | Longest path | Duration at ≤ 8 m/s | Closest pair in flight |
| --- | --- | --- | --- | --- |
| Launch → Globe | 0.44 s | 239 m | 45 s | 2.24 m |
| Globe → Ring | 0.24 s | 168 m | 32 s | 2.28 m |
| Ring → Swell | 0.46 s | 177 m | 33 s | 2.13 m |
| Swell → Word | 0.90 s | 203 m | 38 s | 2.12 m |
| Word → Therefore | 0.62 s | 233 m | 44 s | 2.12 m |
| Therefore → Landing | 0.37 s | 230 m | 43 s | 2.12 m |

The six assignments of 10,000 drones take 3 s in total. A real show also
needs smooth accelerations, margins for the wind and battery planning; this
one only shows the geometry.

## Reproduce it

```console
$ python examples/drone_show.py            # 10,000 drones
$ python examples/drone_show.py --n 4000   # quicker
```

[`examples/drone_show.py`](https://github.com/keckj/deblais/blob/main/examples/drone_show.py)
builds the figures, solves the assignments, checks the spacing of every
figure and the separation along every flight, and writes the viewer data.
