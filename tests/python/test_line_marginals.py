# SPDX-License-Identifier: MIT OR Apache-2.0
from fractions import Fraction

import deblais
import numpy as np
import pytest


@pytest.mark.parametrize("orientation", ["as_given", "swapped"])
@pytest.mark.parametrize("method", ["line", "simplex"])
def test_tiny_endpoint_shipment(orientation, method):
    small = 2.**-60
    # In either coordinate order the far atom contributes one unit of cost.
    for y, b in (([0., 2.**30], [1., small]), ([2.**30, 0.], [small, 1.])):
        p = deblais.solve([0.], y, [1.], b, orientation=orientation, method=method, threads=1)
        assert p.status == "optimal" and p.cost == 1.
        np.testing.assert_array_equal(p.dense()[0], b)


@pytest.mark.parametrize("factor", [1., 3., 1e-150, 1e150])
@pytest.mark.parametrize("orientation", ["as_given", "swapped"])
def test_nearly_equal_cumulative_masses(factor, orientation):
    # The source and target both have two masses near half of their totals.
    # Their exact normalized difference determines all of the objective.
    b = [factor, np.nextafter(factor, np.inf)]
    crossing = 1 - 2 * Fraction(b[0]) / (Fraction(b[0]) + Fraction(b[1]))
    p = deblais.solve([2.**30, 0.], [0., 2.**30], [1., 1.], b, method="line",
                      orientation=orientation, mass_tolerance=1., flows="real", threads=1)
    assert p.status == "optimal"
    assert p.dense()[1, 1] == pytest.approx(float(crossing), rel=3e-15, abs=0)
    assert p.cost == pytest.approx(float(crossing * 2**60), rel=3e-15, abs=0)
