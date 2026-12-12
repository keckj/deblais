# A palette within a range

[`palette_range.py`](https://github.com/keckj/deblais/blob/main/examples/palette_range.py)
gives a photograph the colors of another image, as the
[color transfer](color-transfer.md) does, when the two images do not hold
their colors in the same proportions. A balanced transport takes the
palette in its exact proportions, in the plan if not in the pixels drawn
from it: a night sky that fills two thirds of the photograph receives two
thirds of the palette, the cream of a cup along with its shadows.
[Ferradans, Papadakis, Peyré and Aujol (2014)](https://doi.org/10.1137/130929886)
relax the proportions instead: the sums of the plan stay between a lower and
an upper bound on each side. Here every pixel of the photograph is
recolored, and each color of the palette is used between zero and \(\beta\)
times its share.

Each image is cut into the cells of a grid of the RGB cube. A cell that
holds pixels is a point \(x_i\) or \(y_j\), the mean color of its pixels,
and its mass \(a_i\) or \(b_j\) is its share of the pixels of the image.
The range is a penalty on the palette side only, in an
[unbalanced transport](unbalanced-transport.md) whose sources are fixed,
with \(\beta > 1\):

\[
\min_{P \ge 0} \; \sum_{ij} P_{ij}\, |x_i - y_j|^2 + \lambda \sum_j D(s_j \mid b_j),
\qquad P \mathbf 1 = a, \quad s = P^\top \mathbf 1,
\]

\[
D(s \mid b) = b \left( u \log u + (\beta - u) \log \frac{\beta - u}{\beta - 1} \right),
\qquad u = \frac{s}{b} .
\]

It is the entropy of mixing between what a color gives, \(s\), and what it
has left to give, \(\beta b - s\). It is zero at \(u = 1\), bounded on the
range, and its slope is infinite at both ends: no price takes a color past
\(\beta\) times its share. It is none of `deblais.TV`, `deblais.KL` and
`deblais.L2`, and the two sides differ: the penalty is written as an
expression and passed in a `deblais.Divergence` for the targets, and
`deblais.Fixed()` fixes the sources.

```python
s, share = deblais.penalty_symbols()     # symbols, not to be mixed up with the masses b
u = s / share
entropy = share * (u * symox.log(u) + (3 - u) * symox.log((3 - u) / 2))   # at most 3 times its share

plan = deblais.unbalanced.solve(x, y, a, b,                       # the colors of the two images and their shares
                                deblais.Fixed(),                  # the photograph is fixed
                                deblais.Divergence(entropy, 0.02))  # the palette pays
moved = plan.map()                       # each cell of the photograph at the barycenter of what it sends
recolored = np.clip(photo + (moved - x)[cell_of_pixel].reshape(photo.shape), 0, 1)
```

Each pixel moves with its cell, by the shift from the mean color of the
cell to the barycenter of the colors it is sent to.

![A photograph of a rocket at night recolored with the colors of a cup of coffee by a balanced transport, under a range penalty and at its limit of temperature zero; the law of the penalty for three temperatures; and the use that the last two plans make of the color cell of each pixel of the palette](examples/palette-range.png)

The 11,045 colors of the photograph take the 8,935 colors of the palette,
on a grid of \(64^3\) cells of the RGB cube, with \(\beta = 3\):

| Plan | Shipping cost \(\sum_{ij} P_{ij} \lvert x_i - y_j \rvert^2\) | What the sky becomes |
| --- | --- | --- |
| Balanced | 0.2640 | a glow of cream and orange: it must take the cup |
| Range, \(\lambda = 0.02\) | 0.1165 | the shadows of the palette, used three times |
| Temperature zero | 0.1107 | the same, with a sharper edge |

At the optimum a color of potential \(g\) is used

\[
\frac{s}{b} = \frac{\beta}{1 + (\beta - 1)\, e^{g / \lambda}}
\]

times its share: a Fermi-Dirac law, with \(\lambda\) as its temperature.
The colors of the plan lie on it, each at its potential (bottom, second
panel). The maps on the right show what the photograph takes from the
palette, each pixel of the palette painted with the use of its color cell:
the shadow under the saucer and the dark of the table at three times their
share, the cup hardly at all.

## The limit is a partial transport

As \(\lambda\) goes to zero the penalty tends to the range constraint of
[Chizat, Peyré, Schmitzer and Vialard (2018)](https://doi.org/10.1090/mcom/3303),
zero on the range and infinite outside it, and the law tends to a step: a
color of negative potential is used \(\beta\) times its share, one of
positive potential not at all. At \(g = 0\) the law gives exactly one share
at every temperature, but at the limit any use between zero and
\(\beta\) times the share is allowed. The problem becomes the transport of the whole photograph into \(\beta\) times
the palette, a [partial transport](partial-transport.md), and is solved as
such:

```python
capacity = deblais.solve(x, y, a, 3 * b, mass=a.sum())
```

The two solves check each other. The plan under the penalty is allowed at
the limit, so its shipping cost is at least the capacity cost; its total
cost, shipping plus penalty, is at most the cost of the limit plan under
the penalty, which pays at most \(\lambda\) times the largest value of
\(D / b\) on the range, \(\beta \log \beta\) here:

\[
\text{capacity} \;\le\; \text{shipping} \;\le\; \text{shipping} + \text{penalty} \;\le\; \text{capacity} + \lambda\, \beta \log \beta .
\]

The script prints the capacity, the total cost and the upper bound for
each temperature.

The plans are exact, with their dual certificates under their own penalty.
The balanced plan and the limit are solved directly; each plan under the
penalty is reached through a
[sequence of quadratic problems](unbalanced-transport.md#how-a-divergence-is-solved).

A range that starts above zero, the lower bound of Ferradans et al., is a
penalty of the same kind with a second wall: every color of the palette then
receives at least that share, however far it is (see the
[floor of a penalty](unbalanced-transport.md#a-penalty-of-your-own)).

```bash
python examples/palette_range.py --threads 4
python examples/palette_range.py photo.jpg palette.jpg --most 4 --penalty 0.01
```

## References

- S. Ferradans, N. Papadakis, G. Peyré, J.-F. Aujol. *Regularized discrete
  optimal transport.* SIAM Journal on Imaging Sciences 7(3),
  pp. 1853-1882, 2014.
  [doi:10.1137/130929886](https://doi.org/10.1137/130929886),
  [arXiv:1307.5551](https://arxiv.org/abs/1307.5551). Color transfer with
  the sums of the plan between a lower and an upper bound.
- L. Chizat, G. Peyré, B. Schmitzer, F.-X. Vialard. *Scaling algorithms
  for unbalanced optimal transport problems.* Mathematics of Computation
  87(314), pp. 2563-2609, 2018.
  [doi:10.1090/mcom/3303](https://doi.org/10.1090/mcom/3303). The range
  constraint among the divergences (example 2.7).
