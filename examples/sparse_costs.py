"""Solve transport on three allowed routes, with a free route from 0 to 0."""

import deblais
import numpy as np
from scipy.sparse import csr_matrix

rows = [0, 0, 1]
cols = [0, 1, 1]
unit_costs = [0.0, 5.0, 2.0]
C = csr_matrix((unit_costs, (rows, cols)), shape=(2, 2))

plan = deblais.solve_matrix(C, a=[3, 1], b=[2, 2])
np.testing.assert_array_equal(plan.dense(), [[2, 1], [0, 1]])
np.testing.assert_allclose(plan.cost, 7.0)
print(plan.dense())
print(plan.cost)
