"""Summarize fixed-dimension timing data collected by run.sh."""

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sizes = [1000, 1250, 2500, 5000, 10000]
families = ["uniform", "random"]
labels = {"uniform": "Affectation", "random": "Masses réelles"}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input", type=Path, help="directory with per-job seed-*.csv")
parser.add_argument("output", type=Path)
args = parser.parse_args()
raw = pd.concat(
    [
        pd.read_csv(p).assign(job=p.parent.name)
        for p in sorted(args.input.glob("*/seed-*.csv"))
    ],
    ignore_index=True,
)
keys = ["masses", "n", "seed"]
expected = set(itertools.product(families, sizes, range(1, 4)))
if set(raw[keys].itertuples(index=False, name=None)) != expected or len(raw) != len(
    expected
):
    raise ValueError("Incomplete campaign or duplicate measurements.")
if not (
    (raw.dim == 10000)
    & (raw.method == "simplex")
    & (raw.check == "OK")
    & (raw.threads == 16)
    & (raw.solve_s > 0)
).all():
    raise ValueError(
        "Unexpected solve method, dimension, thread count or validation status."
    )
args.output.mkdir(exist_ok=True, parents=True)
raw.sort_values(keys).to_csv(args.output / "measurements.csv", index=False)
s = raw.groupby(["masses", "n"]).solve_s.agg(["min", "median", "max"])
s["ns_per_pair"] = 1e9 * s["median"] / s.index.get_level_values("n") ** 2
s.to_csv(args.output / "summary.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
summaries = []
for m, color in zip(families, ["#165d91", "#b14e23"]):
    t = s.loc[m]
    x = t.index.to_numpy()
    y = t["median"].to_numpy()
    paired = (
        raw[raw.masses.eq(m)]
        .pivot(index="n", columns="seed", values="solve_s")
        .sort_index()
    )
    p = np.polyfit(np.log(x), np.log(y), 1)[0]
    endpoint_p = np.log10(y[-1] / y[0])
    seed_p = [np.polyfit(np.log(x), np.log(v), 1)[0] for _, v in paired.items()]
    a, b = axes
    a.loglog(x, y, "o-", color=color, label=labels[m])
    a.fill_between(x, t["min"].to_numpy(), t["max"].to_numpy(), color=color, alpha=0.16)
    b.semilogx(x, 1e9 * y / x**2, "o-", color=color, label=labels[m])
    b.fill_between(
        x,
        1e9 * t["min"].to_numpy() / x**2,
        1e9 * t["max"].to_numpy() / x**2,
        color=color,
        alpha=0.16,
    )
    summaries.append(
        dict(
            family=m,
            log_fit=p,
            seed_fit_min=min(seed_p),
            seed_fit_max=max(seed_p),
            endpoint_fit=endpoint_p,
            tenfold=y[-1] / y[0],
            ratio_1250_2500=y[2] / y[1],
            ratio_2500_5000=y[3] / y[2],
            ratio_5000_10000=y[4] / y[3],
        )
    )
ref = s.loc[("uniform", 1000), "median"]
axes[0].loglog(
    [1000, 10000],
    [ref, ref * 100],
    ":",
    color="#505050",
    label="Référence n² (ancrée à 1 000)",
)
axes[0].set_ylabel("Temps de résolution (s)")
axes[1].set_ylabel("Temps de résolution / n² (ns par paire)")
for ax in axes:
    ax.set_xlabel("Points par nuage")
    ax.set_xticks(sizes, ["1 000", "1 250", "2 500", "5 000", "10 000"], rotation=20)
    ax.grid(which="major", color="#d5d9dd")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle(
    "Simplexe forcé · dimension 10 000 · 16 cœurs · médiane et étendue sur trois graines"
)
fig.savefig(args.output / "scaling.png", dpi=180)
pd.DataFrame(summaries).to_csv(args.output / "exponents.csv", index=False)
print(s.to_string())
print(pd.DataFrame(summaries).round(3).to_string(index=False))
