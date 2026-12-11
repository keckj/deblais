# SPDX-License-Identifier: MIT OR Apache-2.0
import concurrent.futures
import os
from pathlib import Path
import subprocess
import sys

import deblais
import numpy as np
import pytest
from calls import solve_compiled


SQUARED = "[](auto x, auto y) { return (x[0] - y[0]) * (x[0] - y[0]); }"
COST = """[](const double* x, const double* y) {
    return 3 * std::abs(x[D-1] - y[D-1]) - x[0] * y[0];
}"""


def test_arbitrary_dimension_and_cost(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    rng = np.random.default_rng(37)
    d = deblais.max_dim + 5
    x, y = rng.normal(size=(9, d)), rng.normal(size=(6, d))
    a, b = np.array([0, 1, 2, 1, 1, 1, 2, 2, 2.0]), np.array([2, 0, 4, 2, 1, 3.0])
    c = 3 * np.abs(x[:, None, -1] - y[None, :, -1]) - x[:, None, 0] * y[None, :, 0]
    p = deblais.solve(x, y, a, b, cost=COST, options=deblais.Options(threads=2))
    ref = deblais.solve_matrix(c, a, b)
    assert p.p is None and p.status == "optimal" and p.cost == pytest.approx(ref.cost)
    np.testing.assert_allclose(p.dense().sum(axis=1), a)
    np.testing.assert_allclose(p.dense().sum(axis=0), b)
    assert np.max(p.f[:, None] + p.g - c) < 1e-10
    assert a @ p.f + b @ p.g == pytest.approx(p.cost)
    np.testing.assert_allclose(p.map(), ref.map(y), equal_nan=True)
    q = solve_compiled(x, y, options=deblais.Options(potentials=False))
    assert q.p == 2 and q.f is None
    assert q.cost == pytest.approx(deblais.solve_matrix(((x[:, None, :] - y) ** 2).sum(-1)).cost)


def test_absolute_coordinates_and_sub_float32_spacing():
    # Every first coordinate on a given side rounds to the same float32.
    # The cost uses the absolute coordinate origins and has a unique reverse assignment.
    t = np.arange(257) / 512
    x = np.column_stack((2**25 + t, np.zeros_like(t)))
    y = np.column_stack((2**26 + t, np.zeros_like(t)))
    cost = """[](const double* x, const double* y) {
        return std::abs((x[0] - 33554432.) + (y[0] - 67108864.) - 0.5);
    }"""
    p = deblais.solve(x, y, cost=cost, options=deblais.Options(threads=2))
    assert p.status == "optimal" and p.cost == 0
    np.testing.assert_array_equal(p.assignment(), np.arange(256, -1, -1))


def test_jit_offset_cost_selects_correct_basis():
    cost = """[](const double* x, const double* y) {
        return x[0] == 0 ? 0x1p52 + y[0] : -0x1p52;
    }"""
    p = deblais.solve([0.0, 1.0], [0.0, 1.0], [2.0, 4.0], [3.0, 3.0], cost=cost)
    assert p.status == "optimal" and p.cost == -(2.0**53)
    np.testing.assert_array_equal(p.dense(), [[2.0, 0.0], [1.0, 3.0]])


def test_failed_compilations_and_nonfinite_costs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="compilation failed"):
        deblais.solve([1], [1], cost="not_valid_cpp!")
    assert not list(tmp_path.rglob("*.so"))
    with pytest.raises(ValueError, match="finite"):
        deblais.solve([0, 2], [1, 2], cost="[](auto x, auto y) { return 1.0/(x[0]-y[0]); }")
    with pytest.raises(ValueError, match="dimension"):
        solve_compiled([[1, 2]], [[2]])
    monkeypatch.setenv("CXX", "deblais-missing-compiler")
    with pytest.raises(RuntimeError, match="CXX"):
        solve_compiled([2], [0])


def test_concurrent_processes_share_disk_cache(tmp_path):
    env = dict(os.environ, XDG_CACHE_HOME=str(tmp_path), OMP_NUM_THREADS="1")
    script = f"import deblais; assert deblais.solve([0.], [2.], cost={SQUARED!r}).cost == 4"

    def run():
        subprocess.run([sys.executable, "-c", script], env=env, check=True)

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(run) for _ in range(2)]
        for future in futures:
            future.result()
    (library,) = Path(tmp_path).rglob("*.so")
    stamp = library.stat().st_mtime_ns
    run()
    assert library.stat().st_mtime_ns == stamp


def test_clear_jit_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert deblais.clear_jit_cache() == 0
    for d in (1, 2):
        solve_compiled(np.zeros((1, d)), np.ones((1, d)))
    cache = tmp_path / "deblais" / "jit"
    unrelated = cache / "other.so"
    unrelated.touch()
    assert deblais.clear_jit_cache() == 2
    assert list(cache.iterdir()) == [unrelated]
    assert deblais.clear_jit_cache() == 0
    assert solve_compiled([0.0], [2.0]).cost == 4
    assert deblais.clear_jit_cache() == 1  # recompilation, even in this process


def test_recompile_while_previous_kernel_is_running(tmp_path, monkeypatch):
    from deblais import _jit
    import threading

    header = tmp_path / "rate.hpp"
    monkeypatch.setenv("CXX", f"c++ -include {header}")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    header.write_text("#define RATE 2.0\n")
    entered, resume = threading.Event(), threading.Event()
    native = _jit._core.solve_jit

    def paused(*args):
        entered.set()
        assert resume.wait(30)
        return native(*args)

    def solve():
        return deblais.solve([0.0], [1.0], cost="[](auto x, auto y) { return RATE; }").cost

    monkeypatch.setattr(_jit._core, "solve_jit", paused)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        old = pool.submit(solve)
        try:
            assert entered.wait(30)
            monkeypatch.setattr(_jit._core, "solve_jit", native)
            header.write_text("#define RATE 7.0\n")
            assert deblais.clear_jit_cache() == 1
            assert solve() == 7
        finally:
            resume.set()
        assert old.result(timeout=30) == 2
    assert solve() == 7


def test_cache_unloads_unused_kernels_and_preserves_active_calls(tmp_path):
    if not Path("/proc/self/maps").is_file():
        pytest.skip("needs Linux process maps")
    script = """
import concurrent.futures
import functools
from pathlib import Path
import threading
import deblais
from deblais import _jit

def mapped():
    return {line[line.index("/"):].removesuffix(" (deleted)") for line in Path("/proc/self/maps").read_text().splitlines()
            if "/deblais/jit/" in line and ".so" in line}

# Exercise eviction with the same cache implementation and a smaller capacity.
_jit._load = functools.lru_cache(maxsize=2)(_jit._load.__wrapped__)
for value in range(4):
    cost = f"[](auto x, auto y) {{ return x[0] + {value}; }}"
    assert deblais.solve([0.], [1.], cost=cost).cost == value
assert len(mapped()) == 2

entered, resume = threading.Event(), threading.Event()
native = _jit._core.solve_jit
def paused(*args):
    entered.set()
    assert resume.wait(10)
    assert len(mapped()) == 1
    return native(*args)
_jit._core.solve_jit = paused
with concurrent.futures.ThreadPoolExecutor(1) as pool:
    result = pool.submit(deblais.solve, [0.], [2.], cost='[](auto x, auto y) { return (x[0] - y[0]) * (x[0] - y[0]); }')
    try:
        assert entered.wait(10)
        assert deblais.clear_jit_cache() == 5
        assert len(mapped()) == 1
    finally:
        resume.set()
    assert result.result(timeout=10).cost == 4
assert not mapped()
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        timeout=60,
        env=dict(os.environ, XDG_CACHE_HOME=str(tmp_path), OMP_NUM_THREADS="1"),
    )


def test_torch_jit():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[2.0]], requires_grad=True)
    y = torch.tensor([[3.0]])
    p = solve_compiled(x, y)
    p.cost.backward()
    torch.testing.assert_close(x.grad, torch.tensor([[-2.0]]))
    with pytest.raises(ValueError, match="coordinate gradients"):
        deblais.solve(x, y, cost=COST)
    a = torch.ones(1, requires_grad=True)
    q = deblais.solve(x.detach(), y, a, torch.ones(1), cost=COST)
    q.cost.backward()
    torch.testing.assert_close(a.grad, q.f)


def test_modulo_sign_and_symbolic_divisors():
    sp = pytest.importorskip("symox", minversion="0.1.2")
    u, v = deblais.symbols(1)
    x, y = u[0], v[0]
    plan = deblais.solve([0.0, 1.0], [1.0, 2.0], cost=sp.Mod(x - y, 3) ** 2)
    assert plan.cost == 0.5
    np.testing.assert_array_equal(plan.assignment(), [1, 0])

    # The integer-valued floor operands are still doubles in the native kernel.
    nested = sp.Mod(sp.Mod(sp.floor(x), sp.floor(y)), x - y)
    for a, b in ((-4.25, 2.5), (4.25, -2.5), (-5.25, -2.5), (5.25, 2.5)):
        expected = float(nested.subs({x: a, y: b}))
        assert deblais.solve([a], [b], cost=nested).cost == expected


@pytest.mark.parametrize("backend", [None, "symox"])  # left out, or as older code spells it
def test_symbolic_coordinate_cost(backend):
    symbolic = pytest.importorskip("symox", minversion="0.1.2")
    u, v = deblais.symbols(2) if backend is None else deblais.symbols(2, backend=backend)
    assert u.shape == v.shape == (2,) and u.dtype == v.dtype == object
    cost = np.array([4, 1]) @ (u - v) ** 2 + symbolic.Max(0, u[0] - v[0])
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0, 1.0], [1.0, 0.0]])
    plan = deblais.solve(x, y, cost=cost)
    np.testing.assert_array_equal(plan.assignment(), [0, 1])
    assert plan.cost == pytest.approx(1.0) and plan.p is None
    # The printer declares named constants inside the generated function.
    shifted = deblais.solve(x, y, cost=cost + symbolic.EulerGamma)
    assert shifted.cost == pytest.approx(1.0 + np.euler_gamma)

    with pytest.raises(ValueError, match="unexpected cost symbol"):
        deblais.solve([0.0], [1.0], cost=u[1])
    with pytest.raises(ValueError, match="unexpected cost symbol"):
        deblais.solve(x, y, cost=cost + symbolic.Symbol("weight"))
    with pytest.raises(ValueError, match="scalar"):
        deblais.solve(x, y, cost=(u - v) ** 2)


def test_missing_symbolic_backends(tmp_path):
    script = """
import sys
sys.modules.update(symox=None)
import deblais
for make in (lambda: deblais.symbols(2), lambda: deblais.symbols(2, backend='symox'), deblais.penalty_symbols):
    try:
        make()
    except ImportError as error:
        assert 'pip install symox' in str(error), error
    else:
        raise AssertionError(make)
assert deblais.solve([0.], [2.], cost='[](auto x, auto y) { return y[0] * y[0]; }').cost == 4
assert deblais.solve([0.], [2.], cost='[](auto x, auto y) { return y[0]; }').cost == 2
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env=dict(os.environ, XDG_CACHE_HOME=str(tmp_path), OMP_NUM_THREADS="1"),
    )


def test_changed_compiler_path_and_timestamp(tmp_path, monkeypatch):
    import shlex
    import shutil

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("needs a C++17 compiler")
    monkeypatch.setenv("CXX", "pricing-cxx")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path = os.environ["PATH"]
    invocations = tmp_path / "invocations"
    cost = "[](const double*, const double*) { return RATE; }"

    def write_tool(directory, rate):
        directory.mkdir(exist_ok=True)
        tool = directory / "pricing-cxx"
        tool.write_text(
            f"#!/bin/sh\necho {rate} >> {shlex.quote(str(invocations))}\n"
            f'exec {shlex.quote(compiler)} -DRATE={rate} "$@"\n'
        )
        tool.chmod(0o755)
        return tool

    def solve(_):
        return deblais.solve([0.0], [1.0], cost=cost).cost

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for directory, rate in ((tmp_path / "one", 2), (tmp_path / "two", 7)):
            tool = write_tool(directory, rate)
            monkeypatch.setenv("PATH", str(directory) + os.pathsep + path)
            assert list(pool.map(solve, range(4))) == [rate] * 4
        stamp = tool.stat().st_mtime_ns
        write_tool(tool.parent, 11)
        os.utime(tool, ns=(stamp, stamp + 2_000_000_000))
        assert list(pool.map(solve, range(4))) == [11] * 4
    assert invocations.read_text().splitlines() == ["2", "7", "11"]


@pytest.mark.parametrize("lookup", ["compiler flag", "quoted include", "CPATH", "CPLUS_INCLUDE_PATH"])
def test_relative_header_location_and_fresh_process(tmp_path, monkeypatch, lookup):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("CPATH", raising=False)
    monkeypatch.delenv("CPLUS_INCLUDE_PATH", raising=False)
    monkeypatch.setenv("CXX", "c++ -include pricing.hpp" if lookup == "compiler flag" else "c++")
    cost = "[](const double*, const double*) { return RATE; }"
    if lookup == "quoted include":
        cost = '[](auto, auto) {\n#include "price.inc"\n}'
    elif lookup in ("CPATH", "CPLUS_INCLUDE_PATH"):
        cost = "[](auto, auto) {\n#include <price.inc>\n}"
    for name, rate in (("one", 2), ("two", 7)):
        project = tmp_path / name
        project.mkdir()
        (project / "pricing.hpp").write_text(f"#define RATE {rate}\n")
        (project / "price.inc").write_text(f"return {rate};\n")
        if lookup in ("CPATH", "CPLUS_INCLUDE_PATH"):
            monkeypatch.setenv(lookup, str(project))
        else:
            monkeypatch.chdir(project)
        assert deblais.solve([0.0], [1.0], cost=cost).cost == rate
    code = f"import deblais; assert deblais.solve([0.], [1.], cost={cost!r}).cost == 7"
    subprocess.run([sys.executable, "-c", code], check=True)
    assert deblais.clear_jit_cache() == 2


def test_compiler_uses_the_captured_project_during_concurrent_change(tmp_path, monkeypatch):
    from deblais import _jit
    import threading

    one, two = tmp_path / "one", tmp_path / "two"
    for project, rate in ((one, 2), (two, 7)):
        project.mkdir()
        (project / "pricing.hpp").write_text(f"#define PROJECT {rate}\n")
        (project / "extra.inc").write_text(f"return PROJECT+{rate};\n")
    monkeypatch.setenv("CXX", "c++ -include pricing.hpp")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.chdir(one)
    monkeypatch.setenv("CPATH", str(one))
    entered, resume = threading.Event(), threading.Event()
    load = _jit._load

    def paused(*args):
        entered.set()
        assert resume.wait(10)
        return load(*args)

    def solve():
        return deblais.solve([0.0], [1.0], cost="[](auto, auto) {\n#include <extra.inc>\n}").cost

    monkeypatch.setattr(_jit, "_load", paused)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        first = pool.submit(solve)
        try:
            assert entered.wait(10)
            monkeypatch.chdir(two)
            monkeypatch.setenv("CPATH", str(two))
        finally:
            resume.set()
        assert first.result(timeout=10) == 4.0
    assert solve() == 14.0
