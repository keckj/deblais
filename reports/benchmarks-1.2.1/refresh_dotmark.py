"""Publish the DOTmark CPU campaign of deblais 1.2.2 and of the grid solvers it is compared with.

Run at the repository root with the per-case result JSONs and the machine
descriptions written by reports/benchmarks-1.2.1/dotmark-cpu/job.sh:

    python reports/benchmarks-1.2.1/refresh_dotmark.py RESULTS MACHINES

Every result must come from a dual-socket AMD EPYC 9655 node. The published
files name the hardware, never the hosts. The HALO and HOT rows of the GPU
file come from the earlier RTX 5090 campaign; only their reference costs are
recomputed here. The deblais cases ran first with 1.2.1 and were rerun with
1.2.2 (see dotmark-cpu/diag/README.md); every deblais result must come from 1.2.2.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from figures import render_dotmark, time_to_solution

sys.path.insert(0, str(Path(__file__).resolve().parent / "dotmark-cpu"))
import campaign  # noqa: E402

DATA = Path("docs/data")
VERSION = "1.2.2"
PREVIOUS = "1.2.1"  # DOTmark files of the first run, replaced by this one
SIDES = campaign.SIDES
THREADS = campaign.THREADS
PAIR = ["class", "n", "first", "second"]
KEY = PAIR + ["threads"]
CAMPAIGN = "deblais-1.2-dotmark-cpu-2026-12"
GPU = "NVIDIA GeForce RTX 5090"
SOLVERS = {
    "deblais": f"deblais {VERSION}",
    "gridot": "GridOT",
    "network_simplex": "network_simplex",
    "matryoshka": "MatryoshkaIIO",
    "bspot": "BSP-OT",
    "shielding": "R transport shielding",
    "halo": "HALO",
    "hot": "HOT",
}
EXACT = ["deblais", "gridot", "network_simplex", "matryoshka"]
APPROXIMATE = ["bspot", "shielding"]
FIELDS = [
    "campaign_id", "solver", "method", "device", "hardware", "class", "n", "first",
    "second", "threads", "status", "usable", "scheduled", "attempts", "wall_seconds",
    "solve_seconds", "recovery_seconds", "cpu_seconds", "peak_memory_mb", "cost",
    "reported_cost", "reported_pixel_cost", "recovery", "arcs", "marginal_error_max",
    "marginal_l1", "negative_mass", "stop", "kkt", "iterations", "limit_seconds",
    "limit_bytes", "exit_code", "note", "reference_cost", "reference_source",
    "reference_vs_archive", "relative_cost_error", "relative_reported_cost_error",
    "reported_minus_reconstructed",
]


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def machines(directory):
    """CPU model of every host, from the machine-JOB.txt files of the campaign jobs."""
    models = {}
    for path in directory.glob("machine-*.txt"):
        text = path.read_text()
        host = re.search(r"^host (\S+)$", text, re.MULTILINE)
        model = re.search(r"^Model name:\s+(.+)$", text, re.MULTILINE)
        sockets = re.search(r"^Socket\(s\):\s+(\d+)$", text, re.MULTILINE)
        if host and model and sockets:
            models[host[1]] = (model[1].strip(), int(sockets[1]))
    return models


def validated(r):
    return bool(
        r["solver_status"] == "optimal"
        and r["marginal_inf"] <= 5e-14
        and r["negative_mass"] == 0
        and math.isclose(r["cost"], r["reported_cost"], rel_tol=1e-10, abs_tol=1e-15)
    )


def cpu_rows(results, models):
    rows = {}
    for key in campaign.cases():
        method, n, group, i, j, t = key
        rows[key] = dict.fromkeys(FIELDS, "") | dict(
            campaign_id=CAMPAIGN, solver=SOLVERS[method], method=method, device="cpu",
            hardware="", status="pending", usable=False, scheduled=True, attempts=0,
            n=n, first=i, second=j, threads=t, **{"class": group},
        )
    hardware = set()
    for path in sorted(results.glob("*.json")):
        r = json.loads(path.read_text())
        key = tuple(r[f] for f in campaign.FIELDS)
        if key not in rows or path.stem != campaign.name(key):
            raise ValueError(f"{path}: not a case of the campaign")
        model, sockets = models.get(r["host"], ("", 0))
        if "AMD EPYC 9655" not in model or sockets != 2 or len(r["cpus"]) != r["threads"]:
            raise ValueError(f"{path}: unexpected node or CPU mask")
        hardware.add(f"2 × {model}")
        row = rows[key]
        row.update(hardware=f"2 × {model}", attempts=1, note=r.get("reason", ""))
        status = r["status"]
        if status == "returned":
            if r["method"] == "deblais":
                if r.get("version") != VERSION:
                    raise ValueError(f"{path}: not a deblais {VERSION} result")
                if r["validated"] != validated(r):
                    raise ValueError(f"{path}: plan validation disagrees with the worker")
                status = r["solver_status"]
                row.update(usable=r["validated"], reported_cost=r["reported_cost"])
            else:
                row.update(usable=math.isfinite(r["cost"]) and r["seconds"] > 0)
            row.update(
                cpu_seconds=r["cpu_seconds"], peak_memory_mb=r["peak_rss_kib"] / 1024,
                cost=r["cost"], arcs=r["arcs"], marginal_error_max=r["marginal_inf"],
                marginal_l1=r["marginal_l1"], negative_mass=r["negative_mass"],
            )
        elif status == "error" or status == "memory_limit":
            error = (r.get("error") or "").strip().splitlines()
            row.update(exit_code=r.get("exit", ""), note=error[-1][:200] if error else "")
        row.update(
            status=status, wall_seconds=r.get("seconds", ""),
            limit_seconds=r.get("limit_seconds", ""), limit_bytes=r.get("limit_bytes", ""),
        )
    if len(hardware) > 1:
        raise ValueError(f"Several CPU models: {hardware}")
    return list(rows.values())


def gpu_rows():
    rows = []
    source = DATA / f"dotmark-gpu-{VERSION}.csv"
    if not source.exists():
        source = DATA / f"dotmark-gpu-{PREVIOUS}.csv"
    for r in read_csv(source):
        rows.append({f: r.get(f, "") for f in FIELDS} | dict(hardware=GPU))
    return rows


def relative(value, base):
    if value == "" or base == "":
        return ""
    delta = abs(float(value) - float(base))
    if float(base) == 0:
        return 0.0 if delta == 0 else ""
    return delta / abs(float(base))


def pair(r):
    return (r["class"], *(int(r[k]) for k in PAIR[1:]))


def update_references(rows):
    archived = {
        pair(r): r["cost"]
        for r in read_csv(DATA / "dotmark-cpu.csv")
        if r["solver"] == "deblais 1.0.0" and r["threads"] == "1" and r["status"] == "optimal"
    }
    local = {}
    for r in rows:
        if r["method"] == "deblais" and r["usable"] in (True, "True"):
            local.setdefault(pair(r), {})[int(r["threads"])] = r["cost"]
    for r in rows:
        old = archived.get(pair(r), "")
        ref = local.get(pair(r), {})
        if len(ref) == 2 and not math.isclose(
            float(ref[1]), float(ref[16]), rel_tol=1e-10, abs_tol=1e-15
        ):
            base, source = "", f"{VERSION} reference disagreement"
        elif ref:
            t = min(ref)
            base, source = ref[t], f"deblais {VERSION}, {t} thread" + ("s" if t > 1 else "")
        else:
            base, source = old, "archived deblais 1.0.0" if old else "unavailable"
        r.update(
            reference_cost=base,
            reference_source=source,
            reference_vs_archive=relative(base, old),
            relative_cost_error=relative(r["cost"], base),
            relative_reported_cost_error=relative(r["reported_cost"], base),
            reported_minus_reconstructed=float(r["reported_cost"]) - float(r["cost"])
            if r["reported_cost"] != "" and r["cost"] != ""
            else "",
        )


def summaries(data):
    """Per solver, thread count and side: returned cases, median time and relative error.

    Side 32 covers the 450 pairs; larger sides cover images 1001-1002 of the ten classes,
    the subset that every CPU solver is scheduled on."""
    cpu = data[data.device.eq("cpu")]
    out = []
    for (method, t, n), g in cpu.groupby(["method", "threads", "n"]):
        subset = g if n == 32 else g[g["first"].eq(1001) & g.second.eq(1002)]
        good = subset[subset.usable]
        out.append(dict(
            solver=SOLVERS[method], method=method, threads=int(t), n=n,
            pairs=len(subset), returned=len(good),
            median_seconds=time_to_solution(subset.wall_seconds.where(subset.usable)),
            median_relative_error=good.relative_cost_error.median(),
            max_relative_error=good.relative_cost_error.max(),
            max_marginal_l1=good.marginal_l1.max(),
        ))
    return pd.DataFrame(out)


def export_tables(root, rows):
    out = root / DATA
    out.mkdir(parents=True)
    parts = []
    for device in ("cpu", "gpu"):
        path = out / f"dotmark-{device}-{VERSION}.csv"
        save_csv(path, [r for r in rows if r["device"] == device])
        parts.append(pd.read_csv(path, float_precision="round_trip"))
    chosen = [r for r in rows if (r["first"], r["second"]) in ((1001, 1002), ("1001", "1002"))]
    save_csv(
        out / f"dotmark-pair-1001-1002-{VERSION}.csv",
        sorted(chosen, key=lambda r: (r["solver"], r["class"], int(r["n"]), str(r["threads"]))),
    )
    data = pd.concat(parts, ignore_index=True)
    data["threads"] = data.threads.astype("Int64")
    data.groupby(["device", "solver", "threads", "status"], dropna=False).size().rename(
        "rows"
    ).to_csv(out / f"dotmark-coverage-{VERSION}.csv")
    data.groupby(["device", "solver", "n", "threads"], dropna=False).agg(
        expected=("scheduled", "sum"),
        recorded=("attempts", lambda col: (col > 0).sum()),
        usable=("usable", "sum"),
    ).to_csv(out / f"dotmark-completion-{VERSION}.csv")
    ours = data[data.method.eq("deblais") & data.usable]
    ours.groupby(["class", "n", "threads"]).wall_seconds.agg(["count", "median", "max"]).to_csv(
        out / f"dotmark-class-medians-{VERSION}.csv"
    )
    summary = summaries(data)
    summary.to_csv(out / f"dotmark-solvers-{VERSION}.csv", index=False)
    return data, summary


def number(value):
    return "-" if pd.isna(value) else f"{value:.3g}"


def error(value):
    if pd.isna(value):
        return "-"
    return "0" if value == 0 else f"{value:.1e}"


def update_table(text, header, rows):
    pattern = rf"(^{re.escape(header)}[^\n]*\n\| ---[^\n]*\n)(?:\|[^\n]*\n)+"
    body = "".join("| " + " | ".join(map(str, row)) + " |\n" for row in rows)
    return edit(text, pattern, lambda m: m[1] + body)


def edit(text, pattern, repl):
    value, hits = re.subn(pattern, repl, text, flags=re.MULTILINE)
    if hits != 1:
        raise ValueError(f"Expected to update one section matching {pattern!r}, found {hits}")
    return value


def documents(data, summary):
    ours = data[data.method.eq("deblais") & data.device.eq("cpu")]
    usable = ours[ours.usable]
    both = (
        usable.pivot(index=PAIR, columns="threads", values="wall_seconds")
        .reindex(columns=list(THREADS))
        .dropna()
    )
    bysize = []
    byclass = {cl: [cl] for cl in campaign.GROUPS}
    for n in SIDES:
        active = usable[usable.n.eq(n)]
        pairs = both[both.index.get_level_values("n") == n]
        bysize.append([
            f"{n} × {n}", 450, active.threads.eq(1).sum(), active.threads.eq(16).sum(),
            len(pairs), number(pairs[1].median()), number(pairs[16].median()),
            number((pairs[1] / pairs[16]).median()),
        ])
        for cl, cells in byclass.items():
            subset = pairs[pairs.index.get_level_values("class") == cl]
            cells.append(
                f"{number(subset[1].median())} / {number(subset[16].median())} ({len(subset)})"
                if len(subset) else "- (0)"
            )
    recorded = int(ours.attempts.gt(0).sum())
    total = len(ours)
    summary_text = (
        f"The campaign completed all {total:,} solves."
        if recorded == total
        else f"The campaign has recorded {recorded:,} of {total:,} solves."
    )
    summary_text += (
        f" Both core counts returned validated optimal plans on {len(both):,} of 2,250 pairs."
    )
    if bysize[-1][4]:
        summary_text += (
            f" At 512 × 512 the median across {bysize[-1][4]} matched "
            f"{'pair' if bysize[-1][4] == 1 else 'pairs'} is {bysize[-1][5]} s on one core "
            f"and {bysize[-1][6]} s on sixteen."
        )
    readme = Path("README.md").read_text()
    readme = edit(
        readme,
        r"^(- \*\*Images and volumes\.\*\* .*?empty cells\.).*?( \[DOTmark timings\].*)$",
        lambda m: m[1] + " " + summary_text + m[2],
    )
    readme = edit(
        readme,
        r"^(deblais \d+\.\d+\.\d+ targets .*?AMD EPYC 9655 node\.).*?( The comparison covers .*)$",
        lambda m: re.sub(r"^deblais \S+", f"deblais {VERSION}", m[1]) + " " + summary_text + m[2],
    )

    path = Path("docs/dotmark.md")
    page = edit(
        path.read_text(),
        r"^(deblais \d+\.\d+\.\d+ runs on .*?AMD EPYC 9655 node\.).*$",
        lambda m: re.sub(r"^deblais \S+", f"deblais {VERSION}", m[1]) + " " + summary_text,
    )
    page = update_table(page, "| Resolution | Target pairs", bysize)
    page = update_table(page, "| Class | 32²", byclass.values())

    small = summary[summary.n.eq(32)].set_index(["method", "threads"])
    paired = ours[ours.n.eq(32) & ours.usable].set_index(KEY).wall_seconds
    rows = []
    for method in EXACT + APPROXIMATE:
        for t in THREADS:
            s = small.loc[(method, t)]
            sel = data[data.method.eq(method) & data.n.eq(32) & data.threads.eq(t) & data.usable]
            ratio = (sel.set_index(KEY).wall_seconds / paired).dropna().median()
            rows.append([
                SOLVERS[method], "exact" if method in EXACT else "approximate", t,
                f"{s.returned} / {s.pairs}", number(s.median_seconds),
                "1" if method == "deblais" else number(ratio),
                error(s.median_relative_error), error(s.max_relative_error),
                error(s.max_marginal_l1),
            ])
    page = update_table(page, "| Solver | Type | Threads | Returned", rows)

    large = summary[summary.n.gt(32)].set_index(["method", "threads", "n"])
    rows = []
    for method in EXACT + APPROXIMATE:
        for t in THREADS:
            cells = [SOLVERS[method], t]
            for n in SIDES[1:]:
                s = large.loc[(method, t, n)]
                cells.append(f"{number(s.median_seconds)} ({s.returned}/{s.pairs})")
            rows.append(cells)
    page = update_table(page, "| Solver | Threads | 64²", rows)
    errors = []
    for method in EXACT[1:] + APPROXIMATE:
        cells = [SOLVERS[method]]
        for n in SIDES[1:]:
            s = large.loc[[(method, t, n) for t in THREADS]]
            cells.append(error(s.max_relative_error.max()))
        errors.append(cells)
    page = update_table(page, "| Solver | Largest relative error at 64²", errors)

    gpu = data[data.device.eq("gpu") & data.usable].sort_values(["solver", "class", "n"])
    page = update_table(page, "| GPU solver | Class | Side", [
        [r.solver, r["class"], r.n, number(r.wall_seconds), error(r.relative_cost_error)]
        for _, r in gpu.iterrows()
    ])
    return {Path("README.md"): readme, path: page}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="directory of per-case result JSONs")
    parser.add_argument("machines", type=Path, help="directory of machine-JOB.txt files")
    args = parser.parse_args()
    rows = cpu_rows(args.results, machines(args.machines)) + gpu_rows()
    update_references(rows)
    with TemporaryDirectory(dir=".") as name:
        stage = Path(name)
        data, summary = export_tables(stage, rows)
        docs = documents(data, summary)
        for path, contents in docs.items():
            (stage / path).write_text(contents)
        out = stage / "docs/perf"
        out.mkdir()
        # The plotting code uses NaN for the GPU thread count.
        data["threads"] = data.threads.astype(float)
        render_dotmark(data, out)
        for path in stage.rglob("*"):
            if path.is_file():
                path.replace(path.relative_to(stage))
    for name in ("whitenoise", "cpu", "gpu", "coverage", "completion", "class-medians", "solvers",
                 "pair-1001-1002"):
        (DATA / f"dotmark-{name}-{PREVIOUS}.csv").unlink(missing_ok=True)
    recorded = sum(r["attempts"] == 1 for r in rows if r["device"] == "cpu")
    print(f"Published {recorded:,} of {len(campaign.cases()):,} CPU cases")


if __name__ == "__main__":
    main()
