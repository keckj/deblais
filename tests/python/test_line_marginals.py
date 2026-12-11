# SPDX-License-Identifier: MIT OR Apache-2.0
from fractions import Fraction

import deblais
import numpy as np
import pytest


@pytest.mark.parametrize("orientation", ["as_given", "swapped"])
@pytest.mark.parametrize("method", ["line", "simplex"])
def test_tiny_endpoint_shipment(orientation, method):
    small = 2.0**-60
    # In either coordinate order the far atom contributes one unit of cost.
    for y, b in (([0.0, 2.0**30], [1.0, small]), ([2.0**30, 0.0], [small, 1.0])):
        p = deblais.solve(
            [0.0], y, [1.0], b, options=deblais.Options(orientation=orientation, method=method, threads=1)
        )
        assert p.status == "optimal" and p.cost == 1.0
        np.testing.assert_array_equal(p.dense()[0], b)


@pytest.mark.parametrize("factor", [1.0, 3.0, 1e-150, 1e150])
@pytest.mark.parametrize("orientation", ["as_given", "swapped"])
def test_nearly_equal_cumulative_masses(factor, orientation):
    # The source and target both have two masses near half of their totals.
    # Their exact normalized difference determines all of the objective.
    b = [factor, np.nextafter(factor, np.inf)]
    crossing = 1 - 2 * Fraction(b[0]) / (Fraction(b[0]) + Fraction(b[1]))
    p = deblais.solve(
        [2.0**30, 0.0],
        [0.0, 2.0**30],
        [1.0, 1.0],
        b,
        options=deblais.Options(method="line", orientation=orientation, mass_tolerance=1.0, flows="real", threads=1),
    )
    assert p.status == "optimal"
    assert p.dense()[1, 1] == pytest.approx(float(crossing), rel=3e-15, abs=0)
    assert p.cost == pytest.approx(float(crossing * 2**60), rel=3e-15, abs=0)


@pytest.mark.parametrize("orientation", ["as_given", "swapped"])
@pytest.mark.parametrize("potentials", [False, True])
def test_inaccurate_nonzero_subnormal_shipment(orientation, potentials):
    # The crossing is almost 1.5 times denorm_min. Rounding to one quantum
    # would reduce the positive, normal objective by one third.
    t = np.ldexp(1.5, -1022)
    x = [0.0, 2.0**30]
    with pytest.raises(RuntimeError, match="line shipment loses precision"):
        deblais.solve(
            x,
            x,
            [t, 1.0],
            [t, np.nextafter(1.0, 2.0)],
            options=deblais.Options(method="line", orientation=orientation, potentials=potentials, threads=1),
        )


@pytest.mark.parametrize("orientation", ["as_given", "swapped"])
@pytest.mark.parametrize("distance", [0.0, 1.0])
def test_exact_subnormal_shipment(orientation, distance):
    # Target normalization halves its original weights. Both shipments
    # are exactly representable, including the smallest positive double.
    h = np.nextafter(0.0, 1.0)
    p = deblais.solve(
        [0.0, 0.0],
        [0.0, distance],
        [1.0, h],
        [2.0, 2 * h],
        options=deblais.Options(method="line", orientation=orientation, mass_tolerance=1.0, threads=1),
    )
    assert p.status == "optimal"
    assert p.cost == distance * h
    assert min(p.mass) == h
