// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Python binding of deblais: _core.solve() and _core.tune(), on float64 NumPy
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

  const char* name(deblais::Orientation o) {
    switch (o) {
      case deblais::Orientation::automatic: return "auto";
      case deblais::Orientation::as_given: return "as_given";
      case deblais::Orientation::swapped: return "swapped";
    }
    return "?";
  }

  deblais::Orientation orientation(const std::string& s) {
    for (deblais::Orientation o : {deblais::Orientation::automatic, deblais::Orientation::as_given,
                                   deblais::Orientation::swapped})
      if (s == name(o)) return o;
    throw py::value_error("deblais: unknown orientation '" + s + "' (auto, as_given, swapped)");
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

  deblais::Options options(const std::string& method_, const std::string& flows_, int threads, bool potentials,
                           double mass_tolerance, int sweeps, int cell, bool auction, bool reverse_bids, int pool,
                           int helpers, int min_size, const std::string& orientation_, double p, bool race_auction) {
    deblais::Options o;
    o.p = p;
    o.method = method(method_);
    o.flows = flows(flows_);
    o.threads = threads;
    o.potentials = potentials;
    o.mass_tolerance = mass_tolerance;
    o.sweeps = sweeps;
    o.cell = cell;
    o.auction = auction;
    o.reverse_bids = reverse_bids;
    o.race_auction = race_auction;
    o.pool = pool;
    o.helpers = helpers;
    o.min_size = min_size;
    o.orientation = orientation(orientation_);
    return o;
  }

  // The tuning fields of solve(), as keyword arguments of deblais.solve()
  py::dict tuningFields(const deblais::Options& o) {
    py::dict d;
    d["method"] = name(o.method);
    d["threads"] = o.threads;
    d["sweeps"] = o.sweeps;
    d["cell"] = o.cell;
    d["min_size"] = o.min_size;
    d["auction"] = o.auction;
    d["reverse_bids"] = o.reverse_bids;
    if (o.race_auction) d["race_auction"] = true;
    d["orientation"] = name(o.orientation);
    if (o.p != 2) d["p"] = o.p;  // the cost, so that solve(**options) solves the same problem
    return d;
  }

  py::dict result(const deblais::Plan& plan) {
    py::dict stats;
    stats["seconds"] = plan.stats.seconds;
    stats["seconds_start"] = plan.stats.seconds_start;
    stats["pivots"] = plan.stats.pivots;
    stats["passes"] = plan.stats.passes;
    stats["levels"] = plan.stats.levels;
    stats["local_problems"] = plan.stats.local_problems;
    stats["auction_bids"] = plan.stats.auction_bids;
    stats["auction_won"] = plan.stats.auction_won;
    stats["threads"] = plan.stats.threads;
    stats["integer_flows"] = plan.stats.integer_flows;
    stats["swapped"] = plan.stats.swapped;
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

  py::dict solve(const Array& x, const Array& y, const py::object& a, const py::object& b, const std::string& method_,
                 const std::string& flows_, int threads, bool potentials, double mass_tolerance, int sweeps, int cell,
                 bool auction, bool reverse_bids, int pool, int helpers, int min_size, const std::string& orientation_,
                 double p, bool race_auction) {
    Array ka, kb;
    const deblais::Cloud source = cloud(x, a, ka, "source"), target = cloud(y, b, kb, "target");
    if (x.shape(1) != y.shape(1)) throw py::value_error("deblais: the two clouds must have the same dimension");
    const deblais::Options o = options(method_, flows_, threads, potentials, mass_tolerance, sweeps, cell, auction,
                                       reverse_bids, pool, helpers, min_size, orientation_, p, race_auction);
    deblais::Plan plan;
    {
      py::gil_scoped_release release;
      plan = deblais::solve((int)x.shape(1), source, target, o);
    }
    return result(plan);
  }

  py::dict tune(const Array& x, const Array& y, const py::object& a, const py::object& b, const std::string& method_,
                const std::string& flows_, int threads, bool potentials, double mass_tolerance, int sweeps, int cell,
                bool auction, bool reverse_bids, int pool, int helpers, int min_size, const std::string& orientation_,
                double p, double max_seconds, double margin, bool race_auction) {
    Array ka, kb;
    const deblais::Cloud source = cloud(x, a, ka, "source"), target = cloud(y, b, kb, "target");
    if (x.shape(1) != y.shape(1)) throw py::value_error("deblais: the two clouds must have the same dimension");
    const deblais::Options o = options(method_, flows_, threads, potentials, mass_tolerance, sweeps, cell, auction,
                                       reverse_bids, pool, helpers, min_size, orientation_, p, race_auction);
    deblais::TuneOptions bounds;
    bounds.max_seconds = max_seconds;
    bounds.margin = margin;
    deblais::Tuning tu;
    {
      py::gil_scoped_release release;
      tu = deblais::tune((int)x.shape(1), source, target, o, bounds);
    }
    py::list trials;
    for (const deblais::Trial& t : tu.trials) {
      py::dict d;
      d["options"] = tuningFields(t.options);
      d["seconds"] = t.seconds;
      trials.append(d);
    }
    py::dict r;
    r["options"] = tuningFields(tu.options);
    r["seconds"] = tu.seconds;
    r["seconds_automatic"] = tu.seconds_automatic;
    r["trials"] = trials;
    r["result"] = result(tu.plan);
    return r;
  }

  py::dict recipe(int dim, std::size_t n1, std::size_t n2, double p) {
    if (dim < 1) throw py::value_error("deblais: the dimension must be positive");
    deblais::Options o;
    o.p = p;
    const deblais::Recipe r = deblais::recipe(dim, n1, n2, o);
    py::dict d;
    d["method"] = name(r.method);
    d["sweeps"] = r.sweeps;
    d["cell"] = r.cell;
    d["min_size"] = r.min_size;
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
        py::arg("auction"), py::arg("reverse_bids"), py::arg("pool"), py::arg("helpers"), py::arg("min_size"),
        py::arg("orientation"), py::arg("p"), py::arg("race_auction") = false);
  m.def("tune", &tune, py::arg("x"), py::arg("y"), py::arg("a"), py::arg("b"), py::arg("method"), py::arg("flows"),
        py::arg("threads"), py::arg("potentials"), py::arg("mass_tolerance"), py::arg("sweeps"), py::arg("cell"),
        py::arg("auction"), py::arg("reverse_bids"), py::arg("pool"), py::arg("helpers"), py::arg("min_size"),
        py::arg("orientation"), py::arg("p"), py::arg("max_seconds"), py::arg("margin"), py::arg("race_auction") = false);
  m.def("recipe", &recipe, py::arg("dim"), py::arg("n1"), py::arg("n2"), py::arg("p"));
  m.def("max_threads", [] { return deblais::detail::maxThreads(); });
}
