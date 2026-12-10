# Color transfer

[`color_transfer.py`](https://github.com/keckj/deblais/blob/main/examples/color_transfer.py)
gives a photograph the colors of another one. The colors of a picture are a
cloud of points in the RGB cube, one per pixel, grouped by cells of the cube:
a point per occupied cell, at the mean color of its pixels and weighted by
their number. The transport between the colors of the photograph (11 045
cells) and those of the palette (8 935 cells) is solved exactly; each cell then
moves to the barycenter of the colors it is sent to (`plan.map()`), and its
pixels move with it. The recolored photograph has the color distribution of
the palette, obtained by moving every color as little as possible.

![A rocket launch recolored with the colors of a cup of coffee](examples/color-transfer.png)

Three seconds on a laptop with 8 cores, transport included.

```bash
python examples/color_transfer.py                        # rocket and coffee, from scikit-image
python examples/color_transfer.py photo.jpg palette.jpg --out recolored.png
```
