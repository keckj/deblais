# Stippling

[`stippling.py`](https://github.com/keckj/deblais/blob/main/examples/stippling.py)
draws a picture with 20 000 dots of ink. The picture is a discrete measure:
one point per pixel (261 479 of them), of mass its darkness. The dots all
have the same mass. An iteration solves the transport between the dots and
the pixels, then moves every dot to the barycenter of the ink it receives.
After a few iterations each dot carries the same amount of ink: the dots are
dense where the picture is dark, sparse where it is light, without clumps and
without a visible grid.

![Stippling of the cameraman picture, from random dots to the drawing after 12 transports](examples/stippling.png)

Twelve transports of 20 000 dots against 261 479 pixels take 52 seconds on a laptop
with 8 cores.

```bash
python examples/stippling.py                     # scikit-image's "camera"
python examples/stippling.py photo.jpg --n 30000
```
