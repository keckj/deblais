# Stippling

[`stippling.py`](https://github.com/keckj/deblais/blob/main/examples/stippling.py)
draws a picture with 20,000 dots of ink. The picture is a discrete measure:
one point per pixel that is not white (261,479 of them), whose mass is its
darkness raised to the power 1.5, for a little contrast. The dots all have
the same mass, and start at random, drawn with the ink as probability. Each
iteration solves the transport between the dots and the pixels, so that
every dot is given the same amount of ink, then moves every dot to the
barycenter of the pixels it is matched with. The dots spread: dense where
the picture is dark and sparse where it is light, with no clumps and no
visible grid.

![Stippling of the cameraman picture, from dots drawn at random with the ink as probability to the drawing after 12 transports](examples/stippling.png)

The twelve transports take 52 seconds on a laptop with 8 cores.

```bash
python examples/stippling.py                     # scikit-image's "camera"
python examples/stippling.py photo.jpg --n 30000
```
