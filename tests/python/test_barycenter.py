# SPDX-License-Identifier: MIT OR Apache-2.0
from fractions import Fraction

import numpy as np
import pytest

import deblais


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_map_checks_label_count_before_reading_values(backend):
    class UnreadLabels:
        shape = (3,)

        def __array__(self, *args, **kwargs):
            raise AssertionError("map read labels with the wrong number of targets")

    x = np.arange(2.0)
    if backend == "torch":
        x = pytest.importorskip("torch").as_tensor(x)
    plan = deblais.solve(x, x)
    with pytest.raises(ValueError, match="one value per target"):
        plan.map(UnreadLabels())


def test_numpy_signed_labels_recover_each_coordinate():
    mass = [0.6, 0.4]
    labels = np.array([[1000000000000029.0, 1e-260], [-1500000000000043.0, 2e-260]])
    expected = [float(sum(Fraction(w) * Fraction(v) for w, v in zip(mass, column))) for column in labels.T]
    for order in ([0, 1], [1, 0]):
        plan = deblais.solve([0.0], [1.0, 2.0], [1.0], np.asarray(mass)[order])
        np.testing.assert_array_equal(plan.map(labels[order])[0], expected)


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
def test_integer_barycenter_keeps_low_bits(backend):
    labels = [[2**60 + 1], [-(2**60)]]
    if backend != "numpy":
        torch = pytest.importorskip("torch")
        if backend == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        points = torch.tensor([0.0], dtype=torch.float64, device=backend)
        labels = torch.tensor(labels, dtype=torch.int64, device=backend)
    else:
        points = np.array([0.0])
        labels = np.asarray(labels, dtype=np.int64)
    plan = deblais.solve(points, [0.0, 1.0], [2.0], [1.0, 1.0])
    assert plan.map(labels).item() == 0.5


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_barycenter_recovers_split_rows_and_preserves_label_gradients(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    b = 2.0**50
    x = torch.tensor([0.0, 10.0, 20.0], dtype=torch.float64, device=device)
    plan = deblais.solve(x, [0.0, 1.0, 10.0, 11.0, 20.0], [3.0, 2.0, 0.0], [1.0, 2.0, 1.0, 1.0, 0.0])
    labels = (
        torch.tensor(
            [[b, 1e-260], [-b / 2 + 0.25, 2e-260], [2.0, 3.0], [4.0, 7.0], [0.0, 0.0]], dtype=x.dtype, device=device
        )
        .reshape(5, 1, 2)
        .requires_grad_()
    )
    mapped = plan.map(labels)
    assert mapped[0, 0, 0].item() == 1 / 6
    torch.testing.assert_close(mapped[:2, 0], x.new_tensor([[1 / 6, 5e-260 / 3], [3.0, 5.0]]), rtol=2e-15, atol=0)
    assert torch.isnan(mapped[2]).all()
    (grad,) = torch.autograd.grad(mapped[:2].sum(), labels)
    torch.testing.assert_close(
        grad[:, 0], x.new_tensor([1 / 3, 2 / 3, 0.5, 0.5, 0])[:, None].expand(-1, 2), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_barycenter_combines_subnormal_moments(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    h = float(np.nextafter(0.0, 1.0))
    x = torch.tensor([0.0], dtype=torch.float64, device=device)
    plan = deblais.solve(x, [0.0, 1.0, 2.0], [3.0], [1.0, 1.0, 1.0])
    assert plan.map(x.new_full((3,), h)).item() == h


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_label_gradient_of_a_shared_target(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.arange(3, dtype=torch.float64, device=device)
    plan = deblais.solve(x, [1.0], [1.0, 1.0, 1.0], [3.0])
    label = x.new_tensor([1.0], requires_grad=True)
    upstream = x.new_tensor([2.0**60, 1.0, -(2.0**60)], requires_grad=True)
    (grad,) = torch.autograd.grad(plan.map(label), label, grad_outputs=upstream, create_graph=True)
    assert grad.item() == 1
    (through_upstream,) = torch.autograd.grad(grad, upstream)
    torch.testing.assert_close(through_upstream, torch.ones_like(upstream), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_label_gradient_combines_tiny_weight_with_large_multiplier(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    h = float(np.nextafter(0.0, 1.0))
    x = torch.tensor([0.0], dtype=torch.float64, device=device)
    plan = deblais.solve(x, [0.0, 0.0], [1e100], [1e100, h], options=deblais.Options(flows="real"))
    labels = x.new_tensor([0.0, 1e300], requires_grad=True)
    projected = plan.map(labels)
    (grad,) = torch.autograd.grad(projected * 1e300, labels)
    expected = float(Fraction(h) * Fraction(1e300) / (Fraction(1e100) + Fraction(h)))
    assert projected.item() == expected
    assert grad[1].item() == expected


@pytest.mark.parametrize("backend", ["numpy", "cpu", "cuda"])
def test_wide_external_labels_are_rounded_after_the_map(backend):
    from decimal import Decimal

    points = np.array([0.0])
    if backend != "numpy":
        torch = pytest.importorskip("torch")
        if backend == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        points = torch.tensor(points, device=backend)

    def mapped(labels):
        n = len(labels)
        plan = deblais.solve(points, np.arange(n), [float(n)], [1.0] * n)
        return plan.map(labels).item()

    assert mapped(np.array([Decimal(2**60 + 1), Decimal(-(2**60))], dtype=object)) == 0.5
    assert mapped(np.array([Decimal("1e400"), Decimal("-1e400"), Decimal(1)], dtype=object)) == 1 / 3
    assert mapped(np.array([2**53 + 1, 2**53 + 2], dtype=np.int64)) == 2**53 + 2
    if np.finfo(np.longdouble).nmant > np.finfo(float).nmant:
        assert mapped(np.array([2**60 + 1, -(2**60)], dtype=np.longdouble)) == 0.5
    if np.finfo(np.longdouble).maxexp > np.finfo(float).maxexp:
        assert mapped(np.array(["1e400", "-1e400", "1"], dtype=np.longdouble)) == 1 / 3


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_adjoint_of_label_adjoint_uses_same_normalized_map(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.zeros(2, dtype=torch.float64, device=device)
    plan = deblais.solve(x, [0.0, 1.0, 2.0], [3.0, 0.0], [1.0, 1.0, 1.0])
    labels = x.new_ones(3, requires_grad=True)
    u = x.new_tensor([1.0, 0.0], requires_grad=True)
    v = x.new_tensor([2.0**60, 1.0, -(2.0**60)], requires_grad=True)
    (g,) = torch.autograd.grad(plan.map(labels), labels, u, create_graph=True)
    (jv,) = torch.autograd.grad(g, u, v, create_graph=True)
    # Empty rows are constant NaN in the public map and have zero variation.
    torch.testing.assert_close(jv, x.new_tensor([1 / 3, 0.0]), rtol=0, atol=0)
    assert plan.map(v)[0].item() == jv[0].item()
    (again,) = torch.autograd.grad(jv, v, x.new_tensor([3.0, 7.0]))
    torch.testing.assert_close(again, torch.ones_like(v), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_adjoint_of_label_adjoint_keeps_tiny_weight(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    h = float(np.nextafter(0.0, 1.0))
    x = torch.zeros(1, dtype=torch.float64, device=device)
    plan = deblais.solve(x, [0.0, 0.0], [1e100], [1e100, h], options=deblais.Options(flows="real"))
    labels = x.new_ones(2, requires_grad=True)
    u = x.new_ones(1, requires_grad=True)
    (g,) = torch.autograd.grad(plan.map(labels), labels, u, create_graph=True)
    (jv,) = torch.autograd.grad(g, u, x.new_tensor([0.0, 1e300]))
    assert jv.item() == float(Fraction(h) * Fraction(1e300) / (Fraction(1e100) + Fraction(h)))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_numpy_plan_projects_tensor_views(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    plan = deblais.solve_grid(np.array([1.0, 0.0]), np.array([0.5, 0.5]))
    for dtype in (torch.float64, torch.bfloat16):
        labels = torch.tensor([[3.0, 1.0, -8.0], [7.0, 2.0, 2.0]], dtype=dtype, device=device, requires_grad=True)
        for values, expected in ((labels, [5.0, 1.5, -3.0]), (labels[:, ::2], [5.0, -3.0])):
            result = plan.map(values)
            assert type(result) is np.ndarray and result.dtype == np.float64
            np.testing.assert_array_equal(result[0], expected)
            assert np.isnan(result[1]).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_numpy_plan_keeps_exact_integer_tensor_labels(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    plan = deblais.solve_matrix([[0.0, 0.0]], [2.0], [1.0, 1.0])
    # Channel one cancels to half a unit. Channel two sits just above
    # a binary64 midpoint. In either case casting the labels first loses a bit.
    large = 2**60
    labels = torch.tensor([[large + 1, large + 127], [-large, large + 131]], dtype=torch.int64, device=device)
    boxed = np.empty((2, 2), dtype=object)
    for i, j in np.ndindex(boxed.shape):
        boxed[i, j] = labels[i, j]
    for values in (labels, boxed):
        np.testing.assert_array_equal(plan.map(values), [[0.5, float(large + 256)]])
