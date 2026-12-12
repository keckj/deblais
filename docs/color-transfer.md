# Color transfer

[`color_transfer.py`](https://github.com/keckj/deblais/blob/main/examples/color_transfer.py)
gives a photograph the colors of another picture, the palette. The colors of
a picture form a cloud of points in the RGB cube, one per pixel, grouped by
cells of the cube: one point per occupied cell, at the mean color of its
pixels and weighted by its share of the pixels, on 64 cells per axis. The transport between the colors of the
photograph (11,045 cells) and those of the palette (8,935 cells) is solved
exactly. Each cell then moves to the barycenter of the colors it is sent to
(`plan.map()`), and its pixels move with it, which keeps the shades inside
a cell. The plan matches the two color distributions exactly, with the least
total squared displacement of the colors. The recolored photograph only
comes close to the palette's distribution: a cell sent to several colors
takes their mean.

![A rocket on its launch pad, a cup of coffee, and the rocket recolored with the colors of the coffee](examples/color-transfer.png)

The transfer takes three seconds on a laptop with 8 cores, transport included.

```bash
python examples/color_transfer.py                        # rocket and coffee, from scikit-image
python examples/color_transfer.py photo.jpg palette.jpg --out figure.png   # the three panels
```
