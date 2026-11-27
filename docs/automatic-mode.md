# Automatic mode

With `method="auto"` (`Method::automatic`, the default), deblais chooses the
method and its parameters from the dimension and the sizes of the problem.
Every method is exact: the choice only changes the running time.

## The rule

| Problem | Method | Parameters |
| --- | --- | --- |
| dimension 1 | `line` | closed form |
| fewer than 2000 points on the larger side | `simplex` | from scratch |
| 2000 points or more | `decomposition` | multiscale start, 2 sweeps per level, cells of 512 sources |

Two more decisions are taken from the masses, whatever the method:

- **Flows**: integers when the masses are uniform on each side or are
  integers, doubles otherwise.
- **Auction**: when there are as many targets as sources with uniform masses
  (an assignment problem), the levels of the multiscale start are solved by an
  auction instead of the simplex.

Inside the simplex, the dynamic trees and the pricing helper threads switch on
by themselves on large problems.

To see the choice without solving:

```python
deblais.recipe(3, 1_000_000, 1_000_000)
# {'method': 'decomposition', 'sweeps': 2, 'cell': 512}
```

```cpp
const deblais::Recipe r = deblais::recipe(3, 1000000, 1000000);
```

and after a solve, `plan.method` is the method that ran.

## Where the threshold comes from

The threshold was measured, not guessed: times in seconds of the three
methods on uniform clouds of the unit square, same number of sources and
targets, 8 threads of a desktop machine (Intel, 8 cores). Best time in bold.

| Points | `simplex` | `multiscale` | `decomposition` |
| ---: | ---: | ---: | ---: |
| 1 000 | **0.018** | | 0.07 |
| 3 000 | 0.10 | **0.06** | **0.06** |
| 6 000 | 0.15 | 0.13 | **0.07** |
| 12 000 | 0.47 | 0.38 | **0.14** |
| 25 000 | 3.7 | 1.5 | **0.2** |
| 50 000 | 12.8 | 4.5 | **1.1** |

The plain simplex wins on small problems, where building the levels of a
multiscale start costs more than the solve. From a few thousand points on, the
domain decomposition wins and the gap widens quickly. The same order holds in
dimension 3 and with random masses (20 000 points: 2.1, 3.3 and 0.77 s), and
on a single thread (40 000 points: 2.8 s for `multiscale`, 1.7 s for
`decomposition`).

`multiscale` alone was never the fastest in these measurements: it stays
available as an explicit method, but the automatic mode does not choose it.

These timings come from one machine and one family of problems. If your
problems are very different (strongly clustered data, very unequal sizes), it
is worth timing the methods once: the result is the same, only the time
changes.

## Overriding

Any option you set is kept; the automatic mode fills in the others.

```python
deblais.solve(x, y, method="simplex")              # force a method
deblais.solve(x, y, sweeps=3, cell=1024)           # tune the decomposition
deblais.solve(x, y, auction=False, flows="real")   # switch off the special cases
```
