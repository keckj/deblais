# SPDX-License-Identifier: MIT OR Apache-2.0
"""A generative network trained with the exact Wasserstein-2 distance.

A small PyTorch network maps Gaussian noise in the plane to points. At each
step a batch of generated points and a batch of the data (eight Gaussian
blobs on a circle, or points spread over the letters of a word) are compared with ``deblais.wasserstein2``: the exact
squared Wasserstein-2 distance between the two batches, no entropic blur. Its
gradient with respect to the generated points is that of the envelope
theorem, :math:`2 a_i (x_i - T(x_i))`, with :math:`T` the optimal assignment:
every generated point is pulled toward the data point it is matched with, and
the gradient flows back into the weights of the network.

    python examples/generative.py
    python examples/generative.py --data word --word OT --batch 8192 --steps 5000

A network is a continuous map: from the Gaussian noise, a connected cloud,
it can only reach a disconnected set like eight blobs or the letters of a
word by stretching thin filaments between them. Thin structures (a tight
spiral) are hard to learn this way: when their width is close to the
sampling noise of W2 between two batches, the gradient no longer sees them.

Needs PyTorch, NumPy, Pillow and Matplotlib.
"""

import argparse
import time

import numpy as np
import torch

import deblais
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from morph import word_cloud  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=("ring", "word"), default="ring")
    parser.add_argument("--word", default="deblais")
    parser.add_argument("--batch", type=int, default=4096, help="points per batch, for the data and the network")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=2e-3, help="learning rate of Adam, decayed to 0 along a cosine")
    parser.add_argument("--out", default="generative.png")
    args = parser.parse_args()

    rng = np.random.default_rng(1)
    if args.data == "word":
        cloud = word_cloud(args.word, 400_000, rng)
    else:  # eight Gaussian blobs of width 0.03 on a circle of radius 0.5
        angle = 2 * np.pi * rng.integers(8, size=400_000) / 8
        cloud = 0.5 * np.c_[np.cos(angle), np.sin(angle)] + 0.03 * rng.normal(size=(400_000, 2))
    data = torch.as_tensor(cloud, dtype=torch.float32)
    torch.manual_seed(1)
    width = 256
    net = torch.nn.Sequential(
        torch.nn.Linear(2, width),
        torch.nn.SiLU(),
        torch.nn.Linear(width, width),
        torch.nn.SiLU(),
        torch.nn.Linear(width, width),
        torch.nn.SiLU(),
        torch.nn.Linear(width, 2),
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    noise = torch.randn(20_000, 2)  # fixed noise for the figures

    shown = {0, args.steps // 30, args.steps // 6, args.steps}
    pictures, losses = {}, []
    start = time.perf_counter()
    for step in range(args.steps + 1):
        if step in shown:
            with torch.no_grad():
                pictures[step] = net(noise).numpy()
        if step == args.steps:
            break
        target = data[torch.randint(len(data), (args.batch,))]
        x = net(torch.randn(args.batch, 2))
        loss = deblais.wasserstein2(x, target)  # uniform masses: an assignment of the two batches
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        if step % 500 == 0:
            print(f"step {step:5d}: W2^2 {loss.item():.2e}  ({time.perf_counter() - start:.1f} s)")
    print(f"{args.steps} steps in {time.perf_counter() - start:.1f} s")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = sorted(shown)
    fig = plt.figure(figsize=(12, 3.2), layout="constrained")
    grid = fig.add_gridspec(1, len(steps) + 2, width_ratios=(1,) * (len(steps) + 1) + (1.4,))
    lo, hi = data.min(0).values.numpy() - 0.05, data.max(0).values.numpy() + 0.05
    for row, k in enumerate(steps):
        ax = fig.add_subplot(grid[0, row])
        p = pictures[k]
        ax.scatter(p[:, 0], p[:, 1], s=0.4, c="tab:blue", linewidths=0, rasterized=True)
        ax.set_title(f"after {k} steps", fontsize=9)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.axis("off")
    ax = fig.add_subplot(grid[0, len(steps)])
    d = data[torch.randint(len(data), (20_000,))].numpy()
    ax.scatter(d[:, 0], d[:, 1], s=0.3, c="0.3", linewidths=0, rasterized=True)
    ax.set_title("data", fontsize=9)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.axis("off")
    ax = fig.add_subplot(grid[0, len(steps) + 1])
    ax.semilogy(losses, lw=0.6, c="tab:blue")
    ax.set_xlabel("step")
    ax.set_title(r"$W_2^2$ between the batches", fontsize=9)
    ax.grid(alpha=0.3)
    fig.savefig(args.out, dpi=170, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
