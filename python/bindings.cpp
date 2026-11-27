// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Python binding of deblais: one function, _core.solve(), on float64 NumPy
// arrays. The package (python/deblais) adds the conversions from and to NumPy
// and PyTorch and the Plan class.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <string>

#include <deblais/deblais.hpp>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

  template <typename T>
  py::array_t<T> toArray(const std::vector<T>& v) {
    py::array_t<T> a((py::ssize_t)v.size());
    if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(T));
    return a;
  }

  const char* name(deblais::Method m) {
    switch (m) {
      case deblais::Method::automatic: return "auto";
      case deblais::Method::line: return "line";
      case deblais::Method::simplex: return "simplex";
      case deblais::Method::multiscale: return "multiscale";
      case deblais::Method::decomposition: return "decomposition";
    }
    return "?";
  }

  deblais::Method method(const std::string& s) {
    for (deblais::Method m : {deblais::Method::automatic, deblais::Method::line, deblais::Method::simplex,
                              deblais::Method::multiscale, deblais::Method::decomposition})
      if (s == name(m)) return m;
    throw py::value_error("deblais: unknown method '" + s + "' (auto, line, simplex, multiscale, decomposition)");
  }

  deblais::Flows flows(const std::string& s) {
    if (s == "auto") return deblais::Flows::automatic;
    if (s == "real") return deblais::Flows::real;
    if (s == "integer") return deblais::Flows::integer;
    throw py::value_error("deblais: unknown flows '" + s + "' (auto, real, integer)");
  }

  deblais::Cloud cloud(const Array& points, const py::object& masses, Array& keep, const char* who) {
    if (points.ndim() != 2) throw py::value_error(std::string("deblais: the ") + who + " points must be a 2D array");
    const std::size_t n = (std::size_t)points.shape(0);
    if (masses.is_none()) return deblais::Cloud(points.data(), n);
    keep = Array::ensure(masses);
    if (!keep || keep.ndim() != 1 || (std::size_t)keep.shape(0) != n)
      throw py::value_error(std::string("deblais: the ") + who + " masses must be a 1D array with one mass per point");
    return deblais::Cloud(points.data(), n, keep.data());
  }

  py::dict solve(const Array& x, const Array& y, const py::object& a, const py::object& b, const std::string& method_,
                 const std::string& flows_, int threads, bool potentials, double mass_tolerance, int sweeps, int cell,
                 bool auction, int pool, int helpers) {
    Array ka, kb;
    const deblais::Cloud source = cloud(x, a, ka, "source"), target = cloud(y, b, kb, "target");
    if (x.shape(1) != y.shape(1)) throw py::value_error("deblais: the two clouds must have the same dimension");
    const int dim = (int)x.shape(1);

    deblais::Options o;
    o.method = method(method_);
    o.flows = flows(flows_);
    o.threads = threads;
    o.potentials = potentials;
    o.mass_tolerance = mass_tolerance;
    o.sweeps = sweeps;
    o.cell = cell;
    o.auction = auction;
    o.pool = pool;
    o.helpers = helpers;

    deblais::Plan plan;
    {
      py::gil_scoped_release release;
      plan = deblais::solve(dim, source, target, o);
    }

    py::dict stats;
    stats["seconds"] = plan.stats.seconds;
    stats["seconds_start"] = plan.stats.seconds_start;
    stats["pivots"] = plan.stats.pivots;
    stats["passes"] = plan.stats.passes;
    stats["levels"] = plan.stats.levels;
    stats["local_problems"] = plan.stats.local_problems;
    stats["auction_bids"] = plan.stats.auction_bids;
    stats["threads"] = plan.stats.threads;
    stats["integer_flows"] = plan.stats.integer_flows;
    stats["max_violation"] = plan.stats.max_violation;

    py::dict r;
    r["status"] = plan.status == deblais::Status::optimal ? "optimal" : "stalled";
    r["method"] = name(plan.method);
    r["cost"] = plan.cost;
    r["source"] = toArray(plan.source);
    r["target"] = toArray(plan.target);
    r["mass"] = toArray(plan.mass);
    if (plan.potential_source.empty()) {
      r["potential_source"] = py::none();
      r["potential_target"] = py::none();
    } else {
      r["potential_source"] = toArray(plan.potential_source);
      r["potential_target"] = toArray(plan.potential_target);
    }
    r["stats"] = stats;
    return r;
  }

  py::dict recipe(int dim, std::size_t n1, std::size_t n2) {
    if (dim < 1) throw py::value_error("deblais: the dimension must be positive");
    const deblais::Recipe r = deblais::recipe(dim, n1, n2);
    py::dict d;
    d["method"] = name(r.method);
    d["sweeps"] = r.sweeps;
    d["cell"] = r.cell;
    return d;
  }

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Compiled core of deblais (see the deblais package).";
  m.attr("__version__") = deblais::version;
  m.attr("max_dim") = DEBLAIS_MAX_DIM;
#ifdef _OPENMP
  m.attr("openmp") = true;
#else
  m.attr("openmp") = false;
#endif
  m.def("solve", &solve, py::arg("x"), py::arg("y"), py::arg("a"), py::arg("b"), py::arg("method"), py::arg("flows"),
        py::arg("threads"), py::arg("potentials"), py::arg("mass_tolerance"), py::arg("sweeps"), py::arg("cell"),
        py::arg("auction"), py::arg("pool"), py::arg("helpers"));
  m.def("recipe", &recipe, py::arg("dim"), py::arg("n1"), py::arg("n2"));
  m.def("max_threads", [] { return deblais::detail::maxThreads(); });
}
