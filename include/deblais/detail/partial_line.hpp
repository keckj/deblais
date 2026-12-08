// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef DEBLAIS_DETAIL_PARTIAL_LINE_HPP
#define DEBLAIS_DETAIL_PARTIAL_LINE_HPP

#include "pricing.hpp"

namespace deblais::detail {

  // Sorted convex 1D distances form a Monge matrix. Subtracting arbitrary
  // column potentials preserves monotone row minimizers, so a divide-and-
  // conquer search prices the real arcs in O((n+m) log n) work. The matrix
  // layer prices the reservoirs: free rows/columns would destroy Monge order.
  template <class Price>
  Pricer makePartialLinePricer(int n, int m, Price price) {
    return [=](const PricingInput& in, std::vector<Candidate>& out) {
      for (int component = 0; component != 2; ++component) {
        std::vector<int> rows;
        for (int i = 0; i < n; ++i)
          if (in.ku[i] == component) rows.push_back(i);
        const double* v = component ? in.v1 : in.v0;
        const auto search = [&](auto&& recurse, int lo, int hi, int left, int right) -> void {
          if (lo >= hi || stopRequested(in.stop)) return;
          const int mid = lo + (hi - lo) / 2, i = rows[mid];
          int best = left;
          long double least = (long double)price(i, left) - v[left];
          for (int j = left + 1; j <= right; ++j) {
            const long double value = (long double)price(i, j) - v[j];
            if (value < least) { least = value; best = j; }
          }
          const double rc = (price(i, best) + in.u[i]) - v[best];
          if (rc < -in.tol) out.push_back({rc, i, best});
          recurse(recurse, lo, mid, left, best);
          recurse(recurse, mid + 1, hi, best, right);
        };
        search(search, 0, (int)rows.size(), 0, m - 1);
      }
    };
  }

}  // namespace deblais::detail

#endif
