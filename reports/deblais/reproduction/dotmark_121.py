"""Reproduce the dated Workstation comparison from the published CSVs and archived reference."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

paper = Path(__file__).resolve().parents[1]
data = Path(__file__).resolve().parent
with (data / "dotmark_121_whitenoise.csv").open() as f:
    measurements = list(csv.DictReader(f))
with (data / "dotmark_121_reference.csv").open() as f:
    references = {int(r["n"]): {k: float(r[k]) for k in ("cost", "lower")}
                  for r in csv.DictReader(f)}

ours = [r for r in measurements if r["method"] == "deblais"]
assert len(ours) == 10 and all((r["class"], r["first"], r["second"]) == ("WhiteNoise", "1001", "1002") for r in ours)
widths = []
for r in sorted(ours, key=lambda row: (int(row["n"]), int(row["threads"]))):
    n, cost, error = int(r["n"]), float(r["cost"]), float(r["marginal_l1"])
    assert float(r["negative_mass"]) == 0
    widths.append((cost - references[n]["lower"] + 2 * (1 - 1/n)**2 * error) / cost)
    print(n, r["threads"], r["wall_seconds"], r["marginal_l1"])
print("Maximum relative width using the archived shifted dual:", max(widths))

fig, panels = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=True)
styles = [("deblais", "1", "deblais, 1 core", "#155d55", "o"),
          ("deblais", "8", "deblais, 8 cores", "#287877", "D"),
          ("halo", "", "HALO", "#a22c36", "*"), ("hot", "", "HOT", "#63528c", "s")]
for side, ax in zip((128, 512), panels):
    for method, threads, label, colour, marker in styles:
        rows = [r for r in measurements if r["method"] == method and r["threads"] == threads
                and r["class"] == "WhiteNoise" and (r["first"], r["second"]) == ("1001", "1002")
                and int(r["n"]) == side and r["usable"] == "True"]
        if not rows:
            continue
        (r,) = rows
        ref = references[side]["cost"]
        err = abs(float(r["cost"]) - ref) / ref
        ax.scatter(max(err, 1e-12), float(r["wall_seconds"]), label=label, c=colour, marker=marker, s=38)
    ax.set(title=f"WhiteNoise, {side} × {side}", xscale="log", yscale="log",
           xlabel="Relative raw-cost discrepancy", xlim=(3.5e-13, 10), ylim=(.15, 50))
    ax.set_xticks([1e-12, 1e-8, 1e-4, 1], [r"$\leq 10^{-12}$", r"$10^{-8}$", r"$10^{-4}$", "1"])
    ax.grid(axis="y", alpha=.2)
    ax.spines[["right", "top"]].set_visible(False)
panels[0].set_ylabel("Elapsed time (s)")
fig.legend(*panels[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8)
fig.subplots_adjust(left=.095, right=.985, bottom=.33, top=.88, wspace=.16)
fig.savefig(paper / "dotmark-121.pdf", metadata={"CreationDate": None, "ModDate": None})
