# SPDX-License-Identifier: MIT OR Apache-2.0
"""Adjoint of the barycentric map on the labels carried by the targets."""
import math
from fractions import Fraction

import numpy as np
import torch

from ._api import _cancelling_sums
from ._torch_power import _BinaryProduct
from ._torch_reduce import _RoundedValue


def _recover(result, source, target, mass, upstream, suspect):
    # For arc (i,j) the adjoint receives upstream[i] * mass[i,j] / row_mass[i].
    # Keep both the normalized weights and their sum exact on affected targets.
    with torch.no_grad():
        rows = suspect.any(dim=1)
        selected = rows[target]
        bad = suspect[rows].cpu().numpy()
        involved = torch.zeros(len(upstream), dtype=torch.bool, device=source.device)
        involved[source[selected]] = True
        source_arcs = involved[source]
        sources = source[source_arcs].cpu().numpy()  # arcs are sorted by source
        masses = mass[source_arcs].cpu().numpy()
        selected_source = source[selected].cpu().numpy()
        groups = target[selected].cpu().numpy()
        carried = upstream[source[selected]].cpu().numpy()
        unique_sources = np.unique(selected_source)
        starts, ends = sources.searchsorted(unique_sources), sources.searchsorted(unique_sources + 1)
        totals = {i: sum(map(Fraction, masses[a:b])) for i, a, b in zip(unique_sources, starts, ends)}
        ratio = [Fraction(m) / totals[i] for i, m in zip(selected_source, mass[selected].cpu().numpy())]
        corrected = result[rows].cpu().numpy().copy()
        ids, counts = np.unique(groups, return_counts=True)
        order = np.argsort(groups, kind="stable")
        start = 0
        for k, count in enumerate(counts):
            group = order[start:start + count]
            for d in np.flatnonzero(bad[k]):
                if not np.isfinite(carried[group, d]).all():
                    continue
                value = sum(ratio[a] * Fraction(carried[a, d]) for a in group)
                try:
                    corrected[k, d] = float(value)
                except OverflowError:
                    corrected[k, d] = math.inf if value > 0 else -math.inf
            start += count
        indices = torch.as_tensor(ids, device=result.device)
        values = torch.as_tensor(corrected, device=result.device)
    return result.index_copy(0, indices, _RoundedValue.apply(result[indices], values))


class BarycentricLabels(torch.autograd.Function):
    @staticmethod
    def forward(ctx, labels, value, source, target, mass, row, weights):
        ctx.n = len(labels)
        ctx.save_for_backward(source, target, mass, row, weights)
        return value

    @staticmethod
    def backward(ctx, upstream):
        source, target, mass, row, weights = ctx.saved_tensors
        g = upstream[source]
        terms = g * weights[:, None]
        precision = torch.finfo(weights.dtype)
        tiny_weight = weights < precision.tiny
        if bool(tiny_weight.any()):
            # Multiply by the incoming derivative before rounding a tiny ratio.
            m, me = torch.frexp(mass[tiny_weight])
            a, ae = torch.frexp(row[source[tiny_weight]])
            wide = _BinaryProduct.apply(g[tiny_weight], (m / a)[:, None], (me - ae)[:, None])
            terms = terms.index_copy(0, torch.nonzero(tiny_weight).flatten(), wide)
        result = g.new_zeros(ctx.n, g.shape[1]).index_add(0, target, terms)
        with torch.no_grad():
            magnitude = torch.zeros_like(result).index_add_(0, target, terms.abs())
            counts = g.new_zeros(ctx.n).index_add_(0, target, torch.ones_like(weights))
            suspect = _cancelling_sums(result, magnitude, counts, precision.eps) | ~torch.isfinite(result)
            suspect[target[tiny_weight]] = True
            low = (terms.abs() < precision.tiny) & (g != 0)
            arcs, columns = torch.nonzero(low, as_tuple=True)
            suspect[target[arcs], columns] = True
        if bool(suspect.any()):
            result = _recover(result, source, target, mass, upstream, suspect)
        return result, None, None, None, None, None, None
