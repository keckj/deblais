# Sparse costs with SciPy

Use a sparse cost matrix when only some routes are allowed. Its row and
column indices select the routes, and its values give the price of moving
one unit on each of them. The example uses SciPy
([installation](getting-started.md#installation)).

| Unit cost | Target 0 (needs 2) | Target 1 (needs 2) |
|---|---:|---:|
| Source 0 (supplies 3) | 0 | 5 |
| Source 1 (supplies 1) | forbidden | 2 |

List the three routes by coordinate. Including `(0, 0)` with a value of zero
lets source 0 ship there for free. Leaving out `(1, 0)` forbids that route,
as an infinite cost would. Every value passed to the solver must be finite.

```python
--8<-- "examples/sparse_costs.py"
```

Target 0 can receive mass only from source 0, so that route carries two
units. The other two routes carry one each. The total is
\(2\times 0+1\times 5+1\times 2=7\). The entries of `plan.dense()` give
**shipped mass**. The entries of the input `C` give **unit cost**.

## Constructing the graph from arrays

SciPy drops zeros when it converts a dense array to CSR. Here,
`csr_matrix([[0., 5.], [0., 2.]])` drops the free route and leaves target 0
unreachable, so solving with the same marginals raises `ValueError`.

In balanced transport, when the route graph has disconnected components,
each component must
balance once the target masses are rescaled to the source total. With only
the two diagonal routes, for example, `a=[1, 2]` and `b=[2, 1]` are
infeasible, although both sides have total mass three.

If you have dense costs and a mask, select the entries by the mask so that
every allowed route survives the conversion.

```python
costs = np.array([[0., 5.], [0., 2.]])
allowed = np.array([[True, True], [False, True]])
i, j = np.nonzero(allowed)
C = csr_matrix((costs[i, j], (i, j)), shape=costs.shape)
```

In SciPy DIA input, each price stored on a diagonal opens a route, zero
included. For example, `scipy.sparse.diags([0., 2.], format="dia")` opens
both diagonal routes; with one unit at each source and target, the
transport costs two. Padding outside the matrix shape, and columns beyond
a short DIA data buffer, open no route. Pass the DIA matrix directly to
keep its free routes through the conversion.

`C.eliminate_zeros()` also removes free routes. SciPy sums duplicate
coordinates, so give each allowed route once when its value is a unit
price. The simplex scans the stored arcs directly, and its optimality
guarantee covers the routes you supply.

## Partial and unbalanced transport

For [partial transport](dense-costs.md#partial-transport), pass `mass` to
`solve_matrix`. Stored routes keep their meaning, free routes included, and
the solver checks whether they can carry the prescribed amount. For
[unbalanced transport](unbalanced-transport.md), a sparse matrix takes the
total variation only. Prices must be nonnegative and `start` is unavailable.
Give one weight for both sides, a second `TV` for the columns, or `Fixed()`
for one side. Every positive mass on a fixed side needs an allowed route.

```python
plan = deblais.unbalanced.solve_matrix(C, [3, 1], [2, 2], deblais.TV(1.0), deblais.Fixed())
```

[Download the Python example](../examples/sparse_costs.py) - [C++ CSR layout](cpp.md#precomputed-transport-costs)
