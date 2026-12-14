// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Python binding of deblais: _core.solve() and _core.tune(), on float64 NumPy
// arrays. The package (python/deblais) adds the conversions from and to NumPy
// and PyTorch and the Plan class.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

#include <deblais/deblais.hpp>

#include "powered_arc_slope.hpp"

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

template <typename T>
py::array_t<T> toArray(const std::vector<T>& v) {
  py::array_t<T> a((py::ssize_t)v.size());
  if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(T));
  return a;
}

void checkGridAxis(py::ssize_t size, double spacing, double origin) {
  if (size <= 0 || size >= (py::ssize_t{1} << 29))
    throw py::value_error("deblais: expected a grid axis with 1 to 2^29-1 cells");
  if (!std::isfinite(deblais::detail::gridCoordinate(size - 1, spacing, origin)))
    throw py::value_error("deblais: a grid coordinate exceeds the float64 range");
}

py::array_t<double> gridAxis(py::ssize_t size, double spacing, double origin) {
  checkGridAxis(size, spacing, origin);
  py::array_t<double> axis(size);
  double* out = axis.mutable_data();
  for (py::ssize_t i = 0; i < size; ++i) out[i] = deblais::detail::gridCoordinate(i, spacing, origin);
  return axis;
}

const char* name(deblais::Method m) {
  switch (m) {
    case deblais::Method::automatic:
      return "auto";
    case deblais::Method::line:
      return "line";
    case deblais::Method::simplex:
      return "simplex";
    case deblais::Method::multiscale:
      return "multiscale";
    case deblais::Method::decomposition:
      return "decomposition";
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
    case deblais::Orientation::automatic:
      return "auto";
    case deblais::Orientation::as_given:
      return "as_given";
    case deblais::Orientation::swapped:
      return "swapped";
  }
  return "?";
}

deblais::Orientation orientation(const std::string& s) {
  for (deblais::Orientation o :
       {deblais::Orientation::automatic, deblais::Orientation::as_given, deblais::Orientation::swapped})
    if (s == name(o)) return o;
  throw py::value_error("deblais: unknown orientation '" + s + "' (auto, as_given, swapped)");
}

const char* name(deblais::Penalty penalty) {
  switch (penalty) {
    case deblais::Penalty::kullback_leibler:
      return "KL";
    case deblais::Penalty::quadratic:
      return "L2";
    case deblais::Penalty::custom:
      return "custom";
    default:
      return "TV";
  }
}

deblais::Penalty penalty(const std::string& s) {
  for (deblais::Penalty v : {deblais::Penalty::total_variation, deblais::Penalty::kullback_leibler,
                             deblais::Penalty::quadratic, deblais::Penalty::custom})
    if (s == name(v)) return v;
  throw py::value_error("deblais: unknown penalty '" + s + "' (TV, KL, L2, custom)");
}

// A penalty function compiled by the Python side: the address of
// void kernel(double r, double a, double* out), which writes the divergence, its slope and its curvature.
void penaltyKernel(double r, double a, double* out, const void* context) {
  reinterpret_cast<void (*)(double, double, double*)>(reinterpret_cast<std::uintptr_t>(context))(r, a, out);
}

// The penalties of the package as the functions of one side, for a plan whose two sides differ:
// total variation (any slope of [-1, 1] at its corner), Kullback-Leibler, quadratic.
void totalVariationKernel(double r, double a, double* out) {
  out[0] = std::abs(r - a);
  out[1] = r > a ? 1 : r < a ? -1 : 0;
  out[2] = 0;
}
void kullbackLeiblerKernel(double r, double a, double* out) {
  out[0] = r > 0 ? r * std::log(r / a) - r + a : a;
  out[1] = std::log(r / a);
  out[2] = 1 / r;
}
void quadraticKernel(double r, double a, double* out) {
  out[0] = (r - a) * (r - a) / 2;
  out[1] = r - a;
  out[2] = 1;
}
std::uintptr_t nativeKernel(const std::string& kind) {
  void (*kernel)(double, double, double*) = kind == "TV"   ? &totalVariationKernel
                                            : kind == "KL" ? &kullbackLeiblerKernel
                                            : kind == "L2" ? &quadraticKernel
                                                           : nullptr;
  if (!kernel) throw py::value_error("deblais: the penalties of the package are 'TV', 'KL' and 'L2'");
  return reinterpret_cast<std::uintptr_t>(kernel);
}

const double* marginal(const py::object& masses, std::size_t n, Array& keep, const char* who) {
  if (masses.is_none()) return nullptr;
  keep = Array::ensure(masses);
  if (!keep || keep.ndim() != 1 || (std::size_t)keep.shape(0) != n)
    throw py::value_error(std::string("deblais: the ") + who + " masses must be a 1D array with one mass per point");
  return keep.data();
}

deblais::Cloud cloud(const Array& points, const py::object& masses, Array& keep, const char* who) {
  if (points.ndim() != 2) throw py::value_error(std::string("deblais: the ") + who + " points must be a 2D array");
  const std::size_t n = (std::size_t)points.shape(0);
  return deblais::Cloud(points.data(), n, marginal(masses, n, keep, who));
}

deblais::MatrixOptions matrixOptions(const std::string& flow_mode, int threads, bool potentials, double mass_tolerance,
                                     std::optional<double> transported_mass, double mass_sum_epsilon,
                                     std::optional<double> unbalanced, std::optional<double> unbalanced_target) {
  if (mass_tolerance < 0 || !std::isfinite(mass_tolerance))
    throw py::value_error("deblais: mass_tolerance must be finite and nonnegative");
  if (unbalanced && transported_mass) throw py::value_error("deblais: unbalanced transport takes no transported mass");
  if (unbalanced_target && !unbalanced)
    throw py::value_error("deblais: the penalty of the targets needs the one of the sources");
  if (unbalanced_target && *unbalanced_target == *unbalanced) unbalanced_target.reset();
  if (unbalanced && !unbalanced_target && !(*unbalanced >= 0 && std::isfinite(2 * *unbalanced)))
    throw py::value_error("deblais: the unbalanced penalty must be finite and nonnegative");
  // One penalty per side of the total variation: either one may be infinite, and fixes its side.
  if (unbalanced_target &&
      (!(*unbalanced >= 0 && *unbalanced_target >= 0) || !std::isfinite(2 * std::min(*unbalanced, *unbalanced_target))))
    throw py::value_error("deblais: the unbalanced penalties must be nonnegative, and one of them finite");
  deblais::MatrixOptions o;
  o.flows = flows(flow_mode);
  o.threads = threads;
  o.potentials = potentials;
  o.mass_tolerance = mass_tolerance;
  o.transported_mass = transported_mass;
  o.mass_sum_epsilon = mass_sum_epsilon;
  o.unbalanced = unbalanced;
  o.unbalanced_target = unbalanced_target;
  return o;
}

/// The law of terms of the penalty of one side: None, or (rates, degrees, coefficients per
/// point), and whether the law follows the marginal from near without being it.
deblais::PenaltyLaw penaltyLaw(const py::object& given) {
  deblais::PenaltyLaw law;
  if (given.is_none()) return law;
  const py::tuple parts = given.cast<py::tuple>();
  if (parts.size() < 3) throw py::value_error("deblais: a penalty law is (rates, degrees, coefficients)");
  law.rates = parts[0].cast<std::vector<double>>();
  law.degrees = parts[1].cast<std::vector<int>>();
  const auto values = parts[2].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
  law.coefficients.assign(values.data(), values.data() + values.size());
  law.approximate = parts.size() > 3 && parts[3].cast<bool>();
  return law;
}

/// PenaltyLaw::inverse_power for the masses of one side, as penaltyLaw reads a law.
py::tuple inversePowerLaw(int power, double scale,
                          const py::array_t<double, py::array::c_style | py::array::forcecast>& masses) {
  const deblais::PenaltyLaw law =
      deblais::PenaltyLaw::inverse_power(power, scale, masses.data(), (std::size_t)masses.size());
  py::array_t<double> values({masses.size(), (py::ssize_t)law.rates.size()});
  std::copy(law.coefficients.begin(), law.coefficients.end(), values.mutable_data());
  return py::make_tuple(law.rates, law.degrees, values, law.approximate);
}

deblais::Options options(const std::string& method_, const deblais::MatrixOptions& common, int sweeps, int cell,
                         bool auction, bool reverse_bids, int pool, int helpers, int min_size,
                         const std::string& orientation_, double p, bool race_auction, const std::string& penalty_,
                         std::optional<std::pair<double, double>> penalties,
                         std::optional<std::pair<py::object, py::object>> kernels) {
  if (!(p > 0) || !std::isfinite(p))
    throw py::value_error("deblais: the exponent p of the cost must be positive and finite");
  deblais::Options o;
  o.p = p;
  o.method = method(method_);
  o.flows = common.flows;
  o.threads = common.threads;
  o.potentials = common.potentials;
  o.mass_tolerance = common.mass_tolerance;
  o.transported_mass = common.transported_mass;
  o.unbalanced = common.unbalanced;
  o.unbalanced_target = common.unbalanced_target;
  o.penalty = penalty(penalty_);
  if (penalties) {  // one for each side, Kullback-Leibler or quadratic
    o.unbalanced = penalties->first;
    o.unbalanced_target = penalties->second;
  }
  if ((o.penalty == deblais::Penalty::custom) != (bool)kernels)
    throw py::value_error("deblais: the custom penalty goes with its two compiled functions");
  if (kernels) {  // the caller keeps the compiled functions and the laws alive for as long as these options live
    // The address of a compiled function, or a divergence given by its law.
    auto function = [](const py::object& kernel) -> deblais::PenaltyFunction {
      if (py::isinstance<deblais::ExpSumDivergence>(kernel))
        return kernel.cast<const deblais::ExpSumDivergence&>().function();
      const auto address = kernel.cast<std::uintptr_t>();
      if (!address) throw py::value_error("deblais: the custom penalty goes with its two compiled functions");
      // A penalty of the package: its function of the library, which certify() knows.
      for (const char* kind : {"TV", "KL", "L2"})
        if (address == nativeKernel(kind))
          return kind[0] == 'T'   ? deblais::PenaltyFunction::total_variation()
                 : kind[0] == 'K' ? deblais::PenaltyFunction::kullback_leibler()
                                  : deblais::PenaltyFunction::quadratic();
      return {&penaltyKernel, reinterpret_cast<const void*>(address)};
    };
    o.penalty_function = function(kernels->first);
    o.penalty_function_target = function(kernels->second);
  }
  o.mass_sum_epsilon = common.mass_sum_epsilon;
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
  if (o.transported_mass) d["m"] = *o.transported_mass;
  if (o.unbalanced_target && *o.unbalanced_target != *o.unbalanced)
    d["unbalanced"] = py::make_tuple(*o.unbalanced, *o.unbalanced_target);
  else if (o.unbalanced)
    d["unbalanced"] = *o.unbalanced;
  if (o.unbalanced && o.penalty != deblais::Penalty::total_variation) d["unbalanced_type"] = name(o.penalty);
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
  stats["penalty_law"] = plan.stats.penalty_law;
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
  r["transported_mass"] = plan.transported_mass;
  r["potential_mass"] = plan.potential_mass;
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

template <class Matrix>
py::dict matrixResult(Matrix matrix, const py::object& a, const py::object& b, const deblais::MatrixOptions& opts) {
  Array ka, kb;
  const auto* supply = marginal(a, matrix.rows, ka, "source");
  const auto* demand = marginal(b, matrix.cols, kb, "target");
  deblais::Plan plan;
  {
    py::gil_scoped_release release;
    plan = deblais::solveMatrix(matrix, supply, demand, opts);
  }
  return result(plan);
}

py::dict solveJit(const Array& x, const Array& y, const py::object& a, const py::object& b, int dim,
                  std::uintptr_t address, const deblais::MatrixOptions& opts, bool monotone, double power,
                  const std::vector<double>& scale) {
  Array ka, kb;
  const auto source = cloud(x, a, ka, "source"), target = cloud(y, b, kb, "target");
  if (dim <= 0 || x.shape(1) != dim || y.shape(1) != dim || !address)
    throw py::value_error("deblais: point dimensions must match the JIT kernel");
  // Every compiled cost, of a formula or of a C++ lambda, goes through SymbolicCost: `monotone`
  // is what the analysis of a formula proved of it (deblais.analyze_cost).
  deblais::SymbolicCost cost;
  cost.kernel = reinterpret_cast<deblais::SymbolicCost::Kernel>(address);
  cost.dim = dim;
  cost.monotone = monotone;
  // |S (x - y)|^power, S = diag(scale), when the analysis proved it: the smooth solves start there.
  cost.power = power;
  cost.scale = scale;
  deblais::Plan plan;
  {
    py::gil_scoped_release release;
    const deblais::detail::ThreadScope scope(opts.threads);
    plan = deblais::solveSymbolic(source, target, cost, opts);
  }
  return result(plan);
}

py::dict solveDense(const Array& c, const py::object& a, const py::object& b, const deblais::MatrixOptions& opts) {
  if (c.ndim() != 2 || c.shape(0) >= (1 << 29) || c.shape(1) >= (1 << 29))
    throw py::value_error("deblais: expected a two-dimensional cost matrix with dimensions below 2^29");
  return matrixResult(deblais::DenseMatrix{c.data(), (int)c.shape(0), (int)c.shape(1)}, a, b, opts);
}

using Indices = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

// A finite weighted derivative can have an unrepresentable unit price,
// or depend on a change smaller than one ulp in the squared norm. Return
// its radial coefficient in binary parts using the solver's cost estimate.
py::tuple poweredArcSlopes(const Array& x, const Array& y, const Array& mass, double p) {
  if (x.ndim() != 2 || y.ndim() != 2 || x.shape(0) != y.shape(0) || x.shape(1) != y.shape(1) || mass.ndim() != 1 ||
      mass.size() != x.shape(0) || !std::isfinite(p) || p <= 0)
    throw py::value_error("deblais: invalid powered arc inputs");
  std::vector<double> mantissa(mass.size());
  std::vector<int> exponent(mass.size());
  {
    py::gil_scoped_release release;
    for (py::ssize_t k = 0; k < mass.size(); ++k)
      std::tie(mantissa[k], exponent[k]) =
          deblais::detail::poweredArcSlope(x.data(k), y.data(k), (int)x.shape(1), mass.data()[k], p);
  }
  return py::make_tuple(toArray(mantissa), toArray(exponent));
}

py::dict solveCsr(const Array& values, const Indices& offsets, const Indices& indices, int rows, int cols,
                  const py::object& a, const py::object& b, const deblais::MatrixOptions& opts) {
  if (offsets.ndim() != 1 || indices.ndim() != 1 || values.ndim() != 1 || offsets.size() != (py::ssize_t)rows + 1 ||
      indices.size() != values.size())
    throw py::value_error("deblais: invalid CSR array lengths");
  return matrixResult(
      deblais::CsrMatrix{values.data(), offsets.data(), indices.data(), (std::size_t)values.size(), rows, cols}, a, b,
      opts);
}

py::dict solve(const Array& x, const Array& y, const py::object& a, const py::object& b, const deblais::Options& o) {
  Array ka, kb;
  const deblais::Cloud source = cloud(x, a, ka, "source"), target = cloud(y, b, kb, "target");
  if (x.shape(1) != y.shape(1)) throw py::value_error("deblais: the two clouds must have the same dimension");
  deblais::Plan plan;
  {
    py::gil_scoped_release release;
    plan = deblais::solve((int)x.shape(1), source, target, o);
  }
  return result(plan);
}

template <int D>
deblais::PenaltyCertificate certifyDim(int dim, const deblais::Cloud& source, const deblais::Cloud& target,
                                       const deblais::Plan& plan, const deblais::Options& o, bool all_pairs) {
  if (dim == D) return deblais::certify<D>(source, target, plan, o, all_pairs);
  if constexpr (D < DEBLAIS_MAX_DIM) return certifyDim<D + 1>(dim, source, target, plan, o, all_pairs);
  throw py::value_error("deblais: certify takes points of dimension 1 to deblais.max_dim");
}

// The certificate of a plan, from the arrays of a Plan and the options of its solve.
py::dict certify(const Array& x, const Array& y, const py::object& a, const py::object& b,
                 const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& source_index,
                 const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& target_index,
                 const Array& mass, double cost, const Array& potential_source, const Array& potential_target,
                 std::optional<double> potential_mass, const deblais::Options& o, bool all_pairs) {
  Array ka, kb;
  const deblais::Cloud source = cloud(x, a, ka, "source"), target = cloud(y, b, kb, "target");
  if (x.shape(1) != y.shape(1)) throw py::value_error("deblais: the two clouds must have the same dimension");
  if (source_index.size() != target_index.size() || source_index.size() != mass.size())
    throw py::value_error("deblais: certify needs one source, one target and one mass for each arc");
  deblais::Plan plan;
  plan.p = o.p;
  plan.cost = cost;
  plan.source.assign(source_index.data(), source_index.data() + source_index.size());
  plan.target.assign(target_index.data(), target_index.data() + target_index.size());
  plan.mass.assign(mass.data(), mass.data() + mass.size());
  plan.potential_source.assign(potential_source.data(), potential_source.data() + potential_source.size());
  plan.potential_target.assign(potential_target.data(), potential_target.data() + potential_target.size());
  plan.potential_mass = potential_mass;
  if (o.transported_mass) plan.transported_mass = o.transported_mass;
  deblais::PenaltyCertificate c;
  {
    py::gil_scoped_release release;
    c = certifyDim<1>((int)x.shape(1), source, target, plan, o, all_pairs);
  }
  py::dict r;
  r["primal"] = c.primal;
  r["dual"] = c.dual;
  r["gap"] = c.gap;
  r["transport_gap"] = c.transport_gap;
  r["source_gap"] = c.source_gap;
  r["target_gap"] = c.target_gap;
  r["marginal_error"] = c.marginal_error;
  r["local_marginal_error"] = c.local_marginal_error;
  r["dual_violation"] = c.dual_violation;
  r["cost_error"] = c.cost_error;
  r["strict_gap"] = c.strict_gap;
  r["repair_cost"] = c.repair_cost;
  r["strict_cost_error"] = c.strict_cost_error;
  r["conditional"] = c.conditional;
  r["optimal"] = c.optimal();
  return r;
}

py::dict tune(const Array& x, const Array& y, const py::object& a, const py::object& b, const deblais::Options& o,
              double max_seconds, double margin) {
  Array ka, kb;
  const deblais::Cloud source = cloud(x, a, ka, "source"), target = cloud(y, b, kb, "target");
  if (x.shape(1) != y.shape(1)) throw py::value_error("deblais: the two clouds must have the same dimension");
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

py::dict recipe(int dim, std::size_t n1, std::size_t n2, double p, bool partial, bool unbalanced) {
  if (dim < 1) throw py::value_error("deblais: the dimension must be positive");
  deblais::Options o;
  o.p = p;
  if (partial) o.transported_mass = 0;
  if (unbalanced) o.unbalanced = 0;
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
  m.def("check_grid_axis", &checkGridAxis);
  m.def("grid_axis", &gridAxis);
  m.def("solve_jit", &solveJit, py::arg("x"), py::arg("y"), py::arg("a"), py::arg("b"), py::arg("dim"),
        py::arg("address"), py::arg("options"), py::arg("monotone") = false, py::arg("power") = 0.0,
        py::arg("scale") = std::vector<double>{});
  m.def("penalty_kernel", &nativeKernel, py::arg("kind"));
  m.def("powered_arc_slopes", &poweredArcSlopes);
  m.def("sensitive_power", &deblais::detail::sensitivePower);
  m.def("solve_dense", &solveDense);
  m.def("solve_csr", &solveCsr);
  m.def("inverse_power_law", &inversePowerLaw);
  py::class_<deblais::ExpSumDivergence>(m, "ExpSumDivergence")
      .def(py::init([](std::vector<double> rates, std::vector<int> degrees, std::vector<double> scaled,
                       std::vector<double> fixed) {
             deblais::ExpSumDivergence law{std::move(rates), std::move(degrees), std::move(scaled), std::move(fixed)};
             law.check();
             return law;
           }),
           py::arg("rates"), py::arg("degrees"), py::arg("scaled"), py::arg("fixed"))
      .def_static(
          "kl_mixture",
          [](const std::vector<double>& shares, const std::vector<double>& rates, double shift) {
            deblais::ExpSumDivergence law = deblais::ExpSumDivergence::kl_mixture(shares, rates, shift);
            law.check();
            return law;
          },
          py::arg("shares"), py::arg("rates"), py::arg("shift"))
      .def_readonly("rates", &deblais::ExpSumDivergence::rates)
      .def_readonly("degrees", &deblais::ExpSumDivergence::degrees)
      .def_readonly("scaled", &deblais::ExpSumDivergence::scaled)
      .def_readonly("fixed", &deblais::ExpSumDivergence::fixed)
      // D(r | a), its derivatives in r and its derivative in a, at points: an array of shape (n, 4).
      .def("values", [](const deblais::ExpSumDivergence& law,
                        const py::array_t<double, py::array::c_style | py::array::forcecast>& r,
                        const py::array_t<double, py::array::c_style | py::array::forcecast>& a) {
        if (r.ndim() != 1 || a.ndim() != 1 || r.size() != a.size())
          throw py::value_error("deblais: the marginals and the masses are two arrays of one size");
        py::array_t<double> out({r.size(), (py::ssize_t)4});
        double* to = out.mutable_data();
        const double *u = r.data(), *v = a.data();
        {
          py::gil_scoped_release free;
          for (py::ssize_t i = 0; i < r.size(); ++i) law.evaluate(u[i], v[i], to + 4 * i);
        }
        return out;
      });
  py::class_<deblais::MatrixOptions>(m, "MatrixOptions")
      .def(py::init(&matrixOptions), py::arg("flows"), py::arg("threads"), py::arg("potentials"),
           py::arg("mass_tolerance"), py::arg("transported_mass") = py::none(),
           py::arg("mass_sum_epsilon") = std::numeric_limits<double>::epsilon(), py::arg("unbalanced") = py::none(),
           py::arg("unbalanced_target") = py::none())
      .def_readonly("potentials", &deblais::MatrixOptions::potentials)
      // A penalty other than the total variation, with its weights, its functions and its laws,
      // as the options of a solve of clouds hold them.
      .def("set_penalty", [](deblais::MatrixOptions& o, const deblais::Options& from) {
        o.unbalanced = from.unbalanced;
        o.unbalanced_target = from.unbalanced_target;
        o.penalty = from.penalty;
        o.penalty_function = from.penalty_function;
        o.penalty_function_target = from.penalty_function_target;
        o.penalty_law = from.penalty_law;
        o.penalty_law_target = from.penalty_law_target;
        o.start_source = from.start_source;
        o.start_target = from.start_target;
      });
  py::class_<deblais::Options>(m, "SolverOptions")
      .def(py::init(&options), py::arg("method"), py::arg("common"), py::arg("sweeps"), py::arg("cell"),
           py::arg("auction"), py::arg("reverse_bids"), py::arg("pool"), py::arg("helpers"), py::arg("min_size"),
           py::arg("orientation"), py::arg("p"), py::arg("race_auction"), py::arg("penalty") = "TV",
           py::arg("penalties") = py::none(), py::arg("kernels") = py::none())
      .def_readonly("p", &deblais::Options::p)
      .def("set_penalty_laws",
           [](deblais::Options& o, const py::object& sources, const py::object& targets) {
             o.penalty_law = penaltyLaw(sources);
             o.penalty_law_target = penaltyLaw(targets);
           })
      .def("set_start",
           [](deblais::Options& o, const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& source,
              const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& target) {
             o.start_source.assign(source.data(), source.data() + source.size());
             o.start_target.assign(target.data(), target.data() + target.size());
           })
      .def("check_dimension", [](const deblais::Options& o, int dim) {
        if (o.method == deblais::Method::line && dim != 1)
          throw py::value_error("deblais: Method::line needs points of dimension 1");
        if (o.method == deblais::Method::line && o.p < 1)
          throw py::value_error("deblais: Method::line needs p >= 1 (a convex cost)");
      });
  m.def("solve", &solve, py::arg("x"), py::arg("y"), py::arg("a"), py::arg("b"), py::arg("options"));
  m.def("certify", &certify, py::arg("x"), py::arg("y"), py::arg("a"), py::arg("b"), py::arg("source"),
        py::arg("target"), py::arg("mass"), py::arg("cost"), py::arg("potential_source"), py::arg("potential_target"),
        py::arg("potential_mass"), py::arg("options"), py::arg("all_pairs") = true);
  m.def("tune", &tune, py::arg("x"), py::arg("y"), py::arg("a"), py::arg("b"), py::arg("options"),
        py::arg("max_seconds"), py::arg("margin"));
  m.def("recipe", &recipe, py::arg("dim"), py::arg("n1"), py::arg("n2"), py::arg("p"), py::arg("partial") = false,
        py::arg("unbalanced") = false);
  m.def("max_threads", [] { return deblais::detail::maxThreads(); });
}
