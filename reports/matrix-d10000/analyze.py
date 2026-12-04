"""Combine the OAR CSV files with the geometric reference for matching inputs."""
import csv
import sys
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
key = lambda r: (int(r["n"]), r["masses"], int(r["seed"]))
with (here.parent / "d10000-simplex/measurements.csv").open() as f:
    reference = {key(r): r for r in csv.DictReader(f)}

rows = []
for path in sorted(Path(sys.argv[1]).glob("*/seed-*.csv")):
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["masses"] == "csr":
                r.update(geom_s="", geom_cost="", cost_delta="")
            else:
                g = reference[key(r)]
                delta = abs(float(r["cost"]) - float(g["cost"]))
                assert delta < 1e-8 and g["check"] == "OK", (path, r, g)
                r.update(geom_s=g["solve_s"], geom_cost=g["cost"], cost_delta=delta)
            rows.append(r)

assert len(rows) == len(set(map(key, rows))) == 33, len(rows)
rows.sort(key=key)
with (here / "measurements.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

def med(group, field):
    return median(float(r[field]) for r in group)

report = [
    "# Simplexe géométrique et matrice dense en dimension 10 000",
    "",
    "Deux nuages indépendants tirés uniformément dans la boîte unité. Même générateur, mêmes masses et mêmes trois graines que la [référence géométrique](../d10000-simplex/README.md). Chaque résolution utilise 16 cœurs physiques d'un nœud bi-socket AMD EPYC 9655. Les trois graines occupent simultanément trois groupes distincts de 16 cœurs sur un socket. La référence provient de la campagne précédente.",
    "",
    "Temps muraux médians en secondes. Le gain divise la médiane géométrique par celle du total dense. La construction inclut l’allocation, les normes au carré, le produit matriciel OpenBLAS en float64 et l’addition des normes. Le temps du simplexe matriciel inclut la validation, les pivots, le plan et ses potentiels. La génération aléatoire et les contrôles indépendants sont hors chrono. Chaque colonne a sa propre médiane.",
    "",
    "| Points par côté | Masses | Construction | Simplexe matriciel | Total dense | Géométrique | Gain |",
    "|---:|:---|---:|---:|---:|---:|---:|",
]
for n in (1000, 1250, 2500, 5000, 10000):
    for family, label in (("uniform", "Affectation"), ("random", "Réelles")):
        group = [r for r in rows if key(r)[:2] == (n, family)]
        assert len(group) == 3
        build, solve, total, geo = [med(group, field) for field in ("build_s", "solve_s", "total_s", "geom_s")]
        report.append(f"| {n} | {label} | {build:.3f} | {solve:.3f} | {total:.3f} | {geo:.3f} | {geo/total:.1f}× |")
csr = [r for r in rows if r["masses"] == "csr"]
delta = max(r["cost_delta"] for r in rows if r["masses"] != "csr")
large = [float(r["build_cpu_per_wall"]) for r in rows if r["n"] == "10000"]
assert len(large) == 6 and min(large) > 2
report.extend([
    "",
    f"Sur les 30 problèmes denses, l’écart maximal de coût avec la référence vaut {delta:.3g}. Les marginales, le coût dual et toutes les contraintes duales ont été contrôlés après chaque résolution.",
    "",
    f"**Creux.** Sur une permutation de 100 000 lignes avec un seul arc de coût zéro par ligne, le total médian vaut {med(csr,'total_s'):.4f} s, dont {med(csr,'solve_s'):.4f} s de simplexe. Le support est fourni et rend l’affectation unique. Ce cas mesure la lecture et la résolution du CSR, sans recherche de voisins.",
    "",
    "La matrice dense seule occupe 8 octets par paire, soit 800 Mo pour 10 000 × 10 000. Construire la matrice une fois permet de la réutiliser lorsque seules les masses changent.",
    "",
    f"À 10 000 points, le rapport temps CPU / temps mural de construction est compris entre {min(large):.1f} et {max(large):.1f}. Les processus sont limités à leurs 16 cœurs avec taskset et OpenBLAS confirme 16 threads.",
    "",
    "Noyau matriciel au commit `3c6caf5`, référence géométrique v1.1.1. OpenBLAS 0.3.29 pthread. [Mesures par graine](measurements.csv) · [Programme C++](bench.cpp) · [Lancement OAR](run.sh).",
])
(here / "README.md").write_text("\n".join(report) + "\n")
