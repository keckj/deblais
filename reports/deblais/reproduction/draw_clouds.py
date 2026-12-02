"""Draw the two benchmark inputs in the same orthographic projection."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("assets", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
fig, axes = plt.subplots(1, 2, figsize=(6.0, 1.75))
for axis, name, seed, colour in zip(axes, ["chair", "toilet"], [0, 1], ["#155d55", "#9b421e"]):
    with np.load(args.assets / f"{name}_0001_points_65536.npz") as data:
        points = data["points"]
    sample = np.random.default_rng(seed).choice(len(points), 4096, replace=False)
    x, y, z = points[sample].T
    phi, theta = np.deg2rad([-62, 18])
    horizontal = -np.sin(phi)*x + np.cos(phi)*y
    depth = np.cos(phi)*x + np.sin(phi)*y
    vertical = np.cos(theta)*z - np.sin(theta)*depth
    axis.scatter(horizontal, vertical, s=.32, alpha=.38, c=colour, linewidths=0)
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.set_title(f"{name}_0001", fontsize=9, fontfamily="monospace", pad=0)
fig.subplots_adjust(wspace=.04, left=.01, right=.99, bottom=.01, top=.87)
fig.savefig(args.output, transparent=True, metadata={"CreationDate": None, "ModDate": None})
