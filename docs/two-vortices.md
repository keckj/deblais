# Particles in two vortices

A camera sees 2,000 particles turn in two vortices, in 48 frames of the unit
square. Between two frames some particles leave the field of view and 4%
vanish at random, new ones come in, and the detector misses 4% of the
particles of each frame. Detections carry no identity: which detection of
the next frame is the same particle?

With \(x_i\) the detections of a frame and \(y_j\) those of the next, deblais
looks for the set of links \(L\), each detection in one link at most, that
minimizes

\[
\sum_{(i,j) \in L} |x_i - y_j|^2 \;+\; \frac{d^2}{2} \, \big( \text{detections left alone} \big) ,
\]

exactly. This is [unbalanced transport](unbalanced-transport.md) with unit
masses. A link longer than \(d\) costs more than leaving its two detections
alone, so \(d\), in sides of the square, is the largest displacement of a
link; a shorter link is made only if no better link needs its detections.

<iframe src="../demo/particle-tracking/?embed" title="Particles in two vortices, interactive view"
        style="display: block; width: 100%; aspect-ratio: 16 / 11; min-height: 520px; border: 0; border-radius: 4px"></iframe>

Move the slider under the curve to change \(d\), switch between transport
and the closest-pairs-first rule, and play the frames. Drag to pan, scroll
(or pinch) to zoom, double-click to zoom on a place. [Open the demo in full
screen](demo/particle-tracking/index.html).

The viewer knows the ground truth of the simulation. A wrong link, in red,
joins two different particles. A missed link, dashed, is a particle seen in
both frames that was not linked to itself.

## The price decides

The second rule is the usual one: link the closest pairs first, each shorter
than \(d\). The table counts the errors of both rules over the 47 pairs of
frames, which hold 83,325 true links. The longest displacement between two
detections of the same particle is 0.0139. A wrong link often leaves a true
link missed too, and then counts in both columns.

| \(d\) | Transport: wrong | missed | Closest first: wrong | missed |
| --- | --- | --- | --- | --- |
| 0.00375 | 3,322 | 29,909 | 3,584 | 30,397 |
| 0.0075 | 5,244 | 10,830 | 6,983 | 13,414 |
| 0.015 | 3,845 | 3,111 | 9,651 | 10,186 |
| 0.03 | 8,503 | 5,541 | 12,070 | 10,186 |
| 0.06 | 22,276 | 16,437 | 14,246 | 10,186 |

With a short \(d\) both rules miss the fast particles. Just above the
longest displacement the transport makes 6,956 errors, wrong plus missed,
and the closest pairs first 19,837. In the vortices a particle moves as far
as the distance to its neighbours, so the closest detection is often
another particle, and a link taken early forces wrong ones later. The
transport settles all the links together.

With a long \(d\) the transport suffers: a long link costs less than two
detections left alone, so particles that vanished are linked to ones that
appeared, and above \(d = 0.04\) it makes more errors than the closest pairs
first. The price is part of the model.

## Reproduce it

```console
$ python examples/particle_tracking.py --frames 48 --demo docs/demo/particle-tracking
```

[`examples/particle_tracking.py`](https://github.com/keckj/deblais/blob/main/examples/particle_tracking.py)
simulates the frames, links them with both rules for 33 values of \(d\)
(1,551 exact solves) and writes the viewer data. The page of the example,
[tracking particles](particle-tracking.md), has the figure and the code.
