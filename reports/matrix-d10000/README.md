# Simplexe géométrique et matrice dense en dimension 10 000

Deux nuages indépendants tirés uniformément dans la boîte unité. Même générateur, mêmes masses et mêmes trois graines que la [référence géométrique](../d10000-simplex/README.md). Chaque résolution utilise 16 cœurs physiques d'un nœud bi-socket AMD EPYC 9655. Les trois graines occupent simultanément trois groupes distincts de 16 cœurs sur un socket. La référence provient de la campagne précédente.

Temps muraux médians en secondes. Le gain divise la médiane géométrique par celle du total dense. La construction inclut l’allocation, les normes au carré, le produit matriciel OpenBLAS en float64 et l’addition des normes. Le temps du simplexe matriciel inclut la validation, les pivots, le plan et ses potentiels. La génération aléatoire et les contrôles indépendants sont hors chrono. Chaque colonne a sa propre médiane.

| Points par côté | Masses | Construction | Simplexe matriciel | Total dense | Géométrique | Gain |
|---:|:---|---:|---:|---:|---:|---:|
| 1000 | Affectation | 0.175 | 0.088 | 0.263 | 9.871 | 37.5× |
| 1000 | Réelles | 0.085 | 0.127 | 0.199 | 10.702 | 53.7× |
| 1250 | Affectation | 0.099 | 0.128 | 0.228 | 11.072 | 48.6× |
| 1250 | Réelles | 0.093 | 0.159 | 0.254 | 14.750 | 58.1× |
| 2500 | Affectation | 0.173 | 0.196 | 0.371 | 54.258 | 146.4× |
| 2500 | Réelles | 0.215 | 0.227 | 0.449 | 58.138 | 129.6× |
| 5000 | Affectation | 0.420 | 0.370 | 0.790 | 223.055 | 282.4× |
| 5000 | Réelles | 0.411 | 0.399 | 0.833 | 219.828 | 263.8× |
| 10000 | Affectation | 1.505 | 1.011 | 2.514 | 941.618 | 374.6× |
| 10000 | Réelles | 1.594 | 1.034 | 2.611 | 984.697 | 377.2× |

Sur les 30 problèmes denses, l’écart maximal de coût avec la référence vaut 1.14e-12. Les marginales, le coût dual et toutes les contraintes duales ont été contrôlés après chaque résolution.

**Creux.** Sur une permutation de 100 000 lignes avec un seul arc de coût zéro par ligne, le total médian vaut 0.2092 s, dont 0.2087 s de simplexe. Le support est fourni et rend l’affectation unique. Ce cas mesure la lecture et la résolution du CSR, sans recherche de voisins.

La matrice dense seule occupe 8 octets par paire, soit 800 Mo pour 10 000 × 10 000. Construire la matrice une fois permet de la réutiliser lorsque seules les masses changent.

À 10 000 points, le rapport temps CPU / temps mural de construction est compris entre 15.9 et 16.0. Les processus sont limités à leurs 16 cœurs avec taskset et OpenBLAS confirme 16 threads.

Noyau matriciel au commit `1ad32d1`, référence géométrique v1.1.1. OpenBLAS 0.3.29 pthread. [Mesures par graine](measurements.csv) · [Programme C++](bench.cpp) · [Lancement OAR](run.sh).
