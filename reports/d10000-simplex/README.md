# Croissance du temps du simplexe en dimension 10 000

Deux nuages indépendants de points uniformes dans le cube unité, distance euclidienne au carré, deblais 1.1.1. Les temps de résolution sont mesurés en secondes avec 16 cœurs physiques AMD EPYC 9655 et trois graines. La dimension et la méthode sont fixées pendant toute la campagne.

| Points par nuage | Affectation (s) | Temps / n² (ns) | Masses réelles (s) | Temps / n² (ns) |
|---:|---:|---:|---:|---:|
| 1 000 | 9,9 | 9 871 | 10,7 | 10 702 |
| 1 250 | 11,1 | 7 086 | 14,8 | 9 440 |
| 2 500 | 54,3 | 8 681 | 58,1 | 9 302 |
| 5 000 | 223,1 | 8 922 | 219,8 | 8 793 |
| 10 000 | 941,6 | 9 416 | 984,7 | 9 847 |

Les temps sont les médianes par taille. La colonne en nanosecondes divise le temps total de résolution par le nombre de paires possibles. Ce quotient serait constant pour une loi exactement proportionnelle à n².

![Durée du simplexe et durée divisée par le nombre de paires](scaling.png)

## Pentes mesurées

| Famille | T(10 000) / T(1 000) | Exposant entre les extrémités | Exposant ajusté aux 5 médianes | Étendue des ajustements par graine |
|---|---:|---:|---:|---:|
| Affectation | 95,4× | 1,98 | 2,04 | 2,04 – 2,05 |
| Masses réelles | 92,0× | 1,96 | 1,97 | 1,95 – 1,98 |

L’ajustement minimise les carrés des écarts sur log(temps) en fonction de log(n). L’exposant entre les extrémités est log10(T(10 000)/T(1 000)). L’étendue entre graines indique la dispersion des trois ajustements.

| Doublement de n | Facteur en affectation | Facteur en masses réelles | Référence n² |
|---|---:|---:|---:|
| 1 250 → 2 500 | 4,90× | 3,94× | 4× |
| 2 500 → 5 000 | 4,11× | 3,78× | 4× |
| 5 000 → 10 000 | 4,22× | 4,48× | 4× |

## Protocole

Le générateur et le [programme de mesure](../high-dim-1.1.1/bench.cpp) sont ceux des essais précédents. Une même graine reproduit les mêmes coordonnées pour les deux familles. En affectation chaque point porte la masse 1/n. En masses réelles, les poids sont tirés indépendamment dans [0,1[ puis décalés de 0,1 et normalisés à une masse totale de un sur chaque nuage. L’option C++ est `deblais::Method::simplex` à chaque taille ; le coût utilise les 10 000 coordonnées.

Version 1.1.1, commit `3d5fdb1`, GCC 14.2, options `-std=c++17 -O3 -march=native -DNDEBUG -fopenmp -DBENCH_DIM=10000`. Job OAR 1823211 pour l’affectation et job 1823212 pour les masses réelles, chacun sur un nœud bi-socket AMD EPYC 9655 (192 cœurs physiques). Chaque graine utilise un groupe disjoint de 16 cœurs sur un même socket et partage sa bande passante mémoire avec les deux autres graines. Les pentes sont calculées séparément sur chaque machine.

Le chronomètre est celui de `solve<10000>`. La génération et la vérification exhaustive par `certify<10000>(..., true)` ont lieu en dehors de ce temps. Les 30 plans ont le statut optimal et passent les contrôles du coût recalculé, des marges, du gap et de la violation duale. Les temps bruts incluent les statistiques de pivots, de passes et la mémoire maximale du processus à la fin de la résolution.

[Mesures par graine](measurements.csv) · [Médianes et étendues](summary.csv) · [Calcul des exposants](exponents.csv) · [Lanceur](run.sh) · [Analyse et tracé](analyze.py)
