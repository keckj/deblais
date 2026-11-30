// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file deblais.hpp
 * @brief Umbrella header of deblais: exact optimal transport between point clouds.
 *
 * @code{.cpp}
 * #include <deblais/deblais.hpp>
 *
 * std::vector<double> x = ..., y = ...;          // n points of dimension 2 each
 * deblais::Plan plan = deblais::solve(2, x, y);
 * plan.cost;                                     // squared Wasserstein-2 distance
 * plan.source[k], plan.target[k], plan.mass[k];  // sparse optimal plan
 * @endcode
 *
 * The library is header only. Compile with C++17 and, for the parallel
 * solvers, OpenMP (`-fopenmp`).
 */

/**
 * @namespace deblais
 * @brief Public interface of the library.
 */
#ifndef DEBLAIS_DEBLAIS_HPP
#define DEBLAIS_DEBLAIS_HPP

#include "certificate.hpp"
#include "custom_cost.hpp"
#include "matrix.hpp"
#include "options.hpp"
#include "plan.hpp"
#include "solve.hpp"
#include "tune.hpp"
#include "version.hpp"

#endif
