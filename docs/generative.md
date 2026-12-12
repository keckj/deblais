# A generative network

[`generative.py`](https://github.com/keckj/deblais/blob/main/examples/generative.py)
trains a small PyTorch network to turn Gaussian noise into eight blobs on a
circle. The loss of a step is the exact squared Wasserstein-2 distance
between a batch of 4,096 generated points and a batch of 4,096 data points,
computed by `deblais.wasserstein2`. Its gradient with respect to the
generated points follows from the envelope theorem, wherever the optimal
assignment is unique,

\[
\nabla_{x_i} W_2^2 = 2\, a_i \,\bigl(x_i - y_{\sigma(i)}\bigr) ,
\]

with \(a_i = 1/4096\) the mass of a point and \(\sigma\) the optimal
assignment of the batch: every generated point is
pulled toward the data point it is matched with, and the gradient flows back
into the weights of the network. There is no entropic regularization, so no
blur.

![20,000 generated points after 0, 200, 1000 and 6000 steps, 20,000 points of the data, and the loss](examples/generative.png)

The network first spreads the noise on a ring, then gathers the ring into
eight blobs. A network is a continuous map, and Gaussian noise is a
connected cloud: the network cannot cut it into eight separate pieces, and
here it leaves thin filaments between the blobs, visible after training. The 6,000 steps,
each an exact transport between 4,096 points, take 35 minutes on a laptop
with 8 cores: the blobs are a hard case for the solver (see
[Performance](performance.md#clustered-clouds)). The loss does not go to
zero: two batches of 4,096 points drawn from the same distribution are
themselves some distance apart, the sampling noise of \(W_2^2\). Details
finer than that noise are hard to learn from batches of this size.

```bash
python examples/generative.py
python examples/generative.py --data word --word OT --batch 8192 --steps 5000
```
