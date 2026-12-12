# Morphing two words

[`morph.py`](https://github.com/keckj/deblais/blob/main/examples/morph.py)
fills the letters of "deblais" and "remblais" with 100,000 grains of sand
each, all of the same mass, and solves the assignment between the two sets:
which grain of the first word goes to which grain of the second, with the
least sum of squared distances. With \(x_i\) the grains of the first word,
\(y_j\) those of the second and \(\sigma\) the optimal assignment, each
grain moves in a straight line to its partner, at constant speed:

\[
x_i(t) = (1 - t)\, x_i + t\, y_{\sigma(i)}, \qquad 0 \le t \le 1 .
\]

This is McCann's displacement interpolation, the shortest path between the
two words in the Wasserstein space \(W_2\). A grain is colored by its height
in the first word. The film plays the same paths, slowed down at both ends.

![Five steps of the morphing of deblais into remblais](examples/morph.png)

<video controls loop muted playsinline style="width: 100%; border-radius: 4px; background: black">
  <source src="../examples/morph.mp4" type="video/mp4">
</video>

The assignment of \(10^5\) grains, among \(10^{10}\) possible pairs, takes 12
seconds on a laptop with 8 cores. Letters are a hard case for the auction
that deblais uses on assignment problems: there are no grains between two
letters, and prices can climb for a long time before a grain crosses the
gap. deblais detects these price wars and hands the problem back to the
simplex (see [Concepts](concepts.md)).

```bash
python examples/morph.py                         # the figure
python examples/morph.py --n 300000 --video morph.mp4
```
