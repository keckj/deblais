# Sparse costs with SciPy

For [partial transport](dense-costs.md#partial-transport), pass `mass` to
`solve_matrix`. Stored routes retain the same meaning, including free
routes; the solver checks whether they can carry the prescribed amount.
For [unbalanced transport](unbalanced-transport.md), a sparse matrix takes
the total variation: `deblais.unbalanced.solve_matrix(C, a, b, deblais.TV(weight))`.

Use a sparse cost matrix when only certain routes are allowed. Its row and
column indices select routes. Its values give the price for moving one unit
on each selected route. This example uses SciPy and
[deblais 1.2.1 or later](getting-started.md#installation).

| Unit cost | Target 0 (needs 2) | Target 1 (needs 2) |
|---|---:|---:|
| Source 0 (supplies 3) | 0 | 5 |
| Source 1 (supplies 1) | forbidden | 2 |

List the three routes by coordinate. Including `(0, 0)` with a value of zero
lets source 0 ship there for free. Leaving out `(1, 0)` forbids that route,
equivalent to assigning it infinite cost. Every value actually passed to
the solver must be finite.

```python
--8<-- "examples/sparse_costs.py"
```

Target 0 can receive mass only from source 0, so that route carries two
units. The other two routes carry one each. The total is
\(2\times 0+1\times 5+1\times 2=7\). The entries of `plan.dense()` give
**shipped mass**. The entries of the input `C` give **unit cost**.

## Constructing the graph from arrays

SciPy drops zeros when converting a dense array to CSR. In this example,
`csr_matrix([[0., 5.], [0., 2.]])` drops the free route and leaves target 0
unreachable. Solving with the same marginals then raises `ValueError`.
When the route graph has disconnected components, each component must
balance after the target masses have been rescaled to the source total.
For example, with only the two diagonal routes, `a=[1, 2]` and
`b=[2, 1]` are infeasible even though both sides have total mass three.

If you have dense costs and a mask, select entries by the mask so all
allowed routes survive the conversion.

```python
costs = np.array([[0., 5.], [0., 2.]])
allowed = np.array([[True, True], [False, True]])
i, j = np.nonzero(allowed)
C = csr_matrix((costs[i, j], (i, j)), shape=costs.shape)
```

For SciPy DIA input, each stored price on a diagonal opens a route, including
zero. For example, `scipy.sparse.diags([0., 2.], format="dia")` opens both
diagonal routes. With one unit at each source and target, the transport costs
two. Padding outside the matrix shape and columns beyond a short DIA data
buffer leave those routes absent. Pass the DIA matrix directly to preserve
its free routes during conversion.

Calling `C.eliminate_zeros()` also removes free routes. SciPy sums duplicate
coordinates, so supply each allowed route once when its value is a unit price.
The simplex scans the stored arcs directly. Its optimality guarantee covers
the routes you supply.

[Download the Python example](../examples/sparse_costs.py) · [C++ CSR layout](cpp.md#precomputed-transport-costs)
