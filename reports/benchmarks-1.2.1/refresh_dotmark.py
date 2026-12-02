"""Publish an Workstation DOTmark rerun from its per-case JSON files. Run at the repository root."""

import argparse
import csv
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from figures import render_dotmark

DATA = Path("docs/data")
VERSION = "1.2.1"
SIDES = (32, 64, 128, 256, 512)
PAIR = ["class", "n", "first", "second"]
KEY = PAIR + ["threads"]
RELEASE = (
    "b0820fa84d9f7ad77c17b9ac593027879cb7520a:"
    "0ad8fd3be3c4d74f1fa8032b31e3841708301da7082b0ef58072c2d46b4f0dbe"
)
RERUN = RELEASE + ":workstation-2026-12-02"


def case(row):
    return (row["class"], *(int(row[k]) for k in KEY[1:]))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def validated(row):
    return (
        row["status"] == "optimal"
        and math.isfinite(row["wall_seconds"])
        and row["wall_seconds"] > 0
        and row["negative_mass"] == 0
        and 0 <= row["marginal_error_max"] <= 5e-14
        and math.isclose(
            row["cost"], row["reported_cost"], rel_tol=1e-10, abs_tol=1e-15
        )
    )


def replace_timings(rows, results):
    slots = {case(r): r for r in rows if r["method"] == "deblais"}
    if len(slots) != 4500:
        raise ValueError(
            f"Expected a 4,500-run manifest, found {len(slots)} distinct runs"
        )
    fields = rows[0].keys()
    preserve = {"solver", "method", "device", "scheduled", *KEY}
    for r in slots.values():
        for k in fields - preserve:
            r[k] = ""
        r.update(campaign_id=RERUN, status="pending", usable="False", attempts="0")

    files = sorted(results.glob("*.json"))
    if not files:
        raise ValueError(f"No per-run JSON files found in {results}")
    for path in files:
        result = json.loads(path.read_text())
        key = case(result)
        target = slots[key]
        if target["status"] != "pending" or result["status"] == "pending":
            raise ValueError(f"Duplicate or unfinished result {path}")
        if result["host"] != "workstation" or not isinstance(result["usable"], bool):
            raise ValueError(f"Invalid host or usability flag in {path}")
        if result["usable"] != validated(result):
            raise ValueError(f"Plan validation disagrees with the worker in {path}")
        for k in result.keys() & fields - preserve - {"campaign_id"}:
            target[k] = str(result[k])
        target["attempts"] = str(result.get("attempts", 1))


def relative(value, base):
    if value == "" or base == "":
        return ""
    delta = abs(float(value) - float(base))
    if float(base) == 0:
        return 0.0 if delta == 0 else ""
    return delta / abs(float(base))


def update_references(rows):
    archived = {
        case(r)[:4]: r["cost"]
        for r in read_csv(DATA / "dotmark-cpu.csv")
        if r["solver"] == "deblais 1.0.0"
        and r["threads"] == "1"
        and r["status"] == "optimal"
    }
    local = {}
    for r in rows:
        if r["method"] == "deblais" and r["usable"] == "True":
            local.setdefault(case(r)[:4], {})[int(r["threads"])] = r["cost"]
    for r in rows:
        pair = tuple([r["class"]] + [int(r[k]) for k in PAIR[1:]])
        old = archived.get(pair, "")
        ref = local.get(pair, {})
        if len(ref) == 2 and not math.isclose(
            float(ref[1]), float(ref[8]), rel_tol=1e-10, abs_tol=1e-15
        ):
            base, source = "", "1.2.1 reference disagreement"
        elif ref:
            t = min(ref)
            base, source = (
                ref[t],
                f"deblais 1.2.1 Workstation {t} thread" + ("s" if t == 8 else ""),
            )
        else:
            base, source = old, "archived deblais 1.0.0" if old else "unavailable"
        r.update(
            reference_cost=base,
            reference_source=source,
            reference_vs_archive=relative(base, old),
            relative_cost_error=relative(r["cost"], base),
            relative_reported_cost_error=relative(r["reported_cost"], base),
            reported_minus_reconstructed=float(r["reported_cost"]) - float(r["cost"])
            if r["reported_cost"] and r["cost"]
            else "",
        )


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_tables(root, rows):
    out = root / DATA
    out.mkdir(parents=True)
    parts = []
    for device in ("cpu", "gpu"):
        subset = [r for r in rows if r["device"] == device]
        path = out / f"dotmark-{device}-{VERSION}.csv"
        save_csv(path, subset)
        parts.append(pd.read_csv(path, float_precision="round_trip"))
    white = [
        r
        for r in rows
        if (r["class"], r["first"], r["second"]) == ("WhiteNoise", "1001", "1002")
    ]
    save_csv(
        out / f"dotmark-whitenoise-{VERSION}.csv",
        sorted(white, key=lambda r: (r["solver"], int(r["n"]), r["threads"])),
    )
    data = pd.concat(parts, ignore_index=True)
    data["threads"] = data.threads.astype("Int64")
    coverage = (
        data.groupby(["device", "solver", "threads", "status"], dropna=False)
        .size()
        .rename("rows")
    )
    coverage.to_csv(out / f"dotmark-coverage-{VERSION}.csv")
    completion = data.groupby(["device", "solver", "n", "threads"], dropna=False).agg(
        expected=("scheduled", "sum"),
        recorded=("attempts", lambda col: (col > 0).sum()),
        usable=("usable", "sum"),
    )
    completion.to_csv(out / f"dotmark-completion-{VERSION}.csv")
    ours = data[data.method.eq("deblais") & data.usable]
    ours.groupby(["class", "n", "threads"]).wall_seconds.agg(
        ["count", "median", "max"]
    ).to_csv(out / f"dotmark-class-medians-{VERSION}.csv")
    return data


def number(value):
    return "—" if pd.isna(value) else f"{value:.3g}"


def update_table(text, header, rows):
    pattern = rf"(^{re.escape(header)}[^\n]*\n\| ---[^\n]*\n)(?:\|[^\n]*\n)+"
    body = "".join("| " + " | ".join(map(str, row)) + " |\n" for row in rows)
    return edit(text, pattern, lambda m: m[1] + body)


def edit(text, pattern, repl):
    value, hits = re.subn(pattern, repl, text, flags=re.MULTILINE)
    if hits != 1:
        raise ValueError(
            f"Expected to update one section matching {pattern!r}, found {hits}"
        )
    return value


def elapsed(case_data, method, t=None):
    sel = case_data[case_data.method.eq(method)]
    if t is not None:
        sel = sel[sel.threads.eq(t)]
    if sel.empty:
        return "outside subset"
    record = sel.iloc[0]
    return (
        number(record.wall_seconds)
        if record.usable
        else record.status.replace("_", " ")
    )


def documents(data):
    ours = data[data.method.eq("deblais")]
    usable = ours[ours.usable]
    both = (
        usable.pivot(index=PAIR, columns="threads", values="wall_seconds")
        .reindex(columns=[1, 8])
        .dropna()
    )
    bysize = []
    byclass = {cl: [cl] for cl in sorted(ours["class"].unique())}
    for n in SIDES:
        active = usable[usable.n.eq(n)]
        pairs = both[both.index.get_level_values("n") == n]
        bysize.append(
            [
                f"{n} × {n}",
                450,
                active.threads.eq(1).sum(),
                active.threads.eq(8).sum(),
                len(pairs),
                number(pairs[1].median()),
                number(pairs[8].median()),
                number((pairs[1] / pairs[8]).median()),
            ]
        )
        for cl, cells in byclass.items():
            subset = pairs[pairs.index.get_level_values("class") == cl]
            cells.append(
                f"{number(subset[1].median())} / {number(subset[8].median())} ({len(subset)})"
                if len(subset)
                else "— (0)"
            )
    total = int(ours.attempts.gt(0).sum())
    summary = (
        f"The December 2 Workstation run has recorded {total:,} of 4,500 runs. "
        f"Both core counts returned validated optimal plans on {len(both):,} of 2,250 pairs."
    )
    if total == 4500:
        summary = (
            f"The December 2 Workstation run completed all 4,500 solves. "
            f"Both core counts returned validated optimal plans on {len(both):,} of 2,250 pairs."
        )
    if bysize[-1][4]:
        summary += (
            f" At 512 × 512 the median across {bysize[-1][4]} matched "
            f"{'pair' if bysize[-1][4] == 1 else 'pairs'} is {bysize[-1][5]} s on one core "
            f"and {bysize[-1][6]} s on eight."
        )
    readme = Path("README.md").read_text()
    readme = edit(
        readme,
        r"^(- \*\*Images and volumes\.\*\* .*?empty cells\.).*?( \[DOTmark timings\].*)$",
        lambda m: m[1] + " " + summary + m[2],
    )
    readme = edit(
        readme,
        r"^(deblais 1\.2\.1 .*?i7-9700K on Workstation\.).*?( The comparison covers .*)$",
        lambda m: m[1] + " " + summary + m[2],
    )

    path = Path("docs/dotmark.md")
    page = edit(
        path.read_text(),
        r"^(deblais 1\.2\.1 runs .*?in Workstation\.).*$",
        lambda m: m[1] + " " + summary,
    )
    page = update_table(page, "| Resolution | Target pairs", bysize)
    page = update_table(page, "| Class | 32²", byclass.values())

    outcomes = []
    for (device, solver), group in data.groupby(["device", "solver"]):
        skipped = group[group.attempts.gt(0) & ~group.usable].status.value_counts()
        outcomes.append(
            [
                solver,
                device.upper(),
                f"{group.scheduled.sum():,}",
                f"{group.usable.sum():,}",
                f"{group.status.eq('pending').sum():,}",
                ", ".join(
                    f"{count:,} {status}" for status, count in sorted(skipped.items())
                )
                or "—",
                number(group.loc[group.usable, "n"].max()),
            ]
        )
    page = update_table(page, "| Solver | Device | Scheduled", outcomes)
    refs = data[data.usable & data.method.ne("deblais")].reference_source.value_counts()
    sources = ", ".join(
        f"{name} ({count} comparison runs)" for name, count in refs.items()
    )
    page = edit(
        page,
        r"The reference sources for completed comparison runs are .*?\.$",
        "The reference sources for completed comparison runs are " + sources + ".",
    )

    rows = []
    chosen = data[data["first"].eq(1001) & data.second.eq(1002)]
    for cl in ("WhiteNoise", "Shapes", "ClassicImages"):
        for n in (256, 512):
            case_data = chosen[chosen["class"].eq(cl) & chosen.n.eq(n)]

            hot = case_data[case_data.method.eq("hot") & case_data.usable]
            errors = (
                " / ".join(
                    number(hot.iloc[0][key])
                    for key in ("relative_reported_cost_error", "relative_cost_error")
                )
                if len(hot)
                else "—"
            )
            rows.append(
                [
                    cl,
                    n,
                    elapsed(case_data, "deblais", 1),
                    elapsed(case_data, "deblais", 8),
                    elapsed(case_data, "gridot", 1)
                    + " / "
                    + elapsed(case_data, "gridot", 8),
                    elapsed(case_data, "halo"),
                    elapsed(case_data, "hot"),
                    errors,
                ]
            )
    page = update_table(page, "| Class | Side | deblais 1T", rows)
    return {Path("README.md"): readme, path: page}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, help="directory containing per-case Workstation JSON files"
    )
    args = parser.parse_args()
    cpu = read_csv(DATA / f"dotmark-cpu-{VERSION}.csv")
    gpu = read_csv(DATA / f"dotmark-gpu-{VERSION}.csv")
    replace_timings(cpu, args.results)
    rows = cpu + gpu
    update_references(rows)
    with TemporaryDirectory(dir=".") as name:
        stage = Path(name)
        data = export_tables(stage, rows)
        docs = documents(data)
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
    print(
        f"Published {sum(r['method'] == 'deblais' and r['attempts'] != '0' for r in cpu):,} of 4,500 Workstation runs"
    )


if __name__ == "__main__":
    main()
