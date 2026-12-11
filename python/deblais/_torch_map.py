# SPDX-License-Identifier: MIT OR Apache-2.0
"""Barycentric projection of target labels and its adjoint on PyTorch tensors."""
import math
from fractions import Fraction

import numpy as np
import torch

from ._api import _cancelling_sums, _numpy, _numpy_barycenter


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
            group = order[start : start + count]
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
    return result.index_copy(0, indices, values)


def project_labels(labels, source, target, mass, row, weights, original=None):
    """Apply the row-normalized transport matrix; empty rows map linearly to zero."""
    with torch.no_grad():
        flat = labels.detach()
        out = flat.new_zeros(row.shape[0], flat.shape[1])
        moments = weights[:, None] * flat[target]
        out.index_add_(0, source, moments)
        precision = torch.finfo(weights.dtype)
        magnitude = torch.zeros_like(out).index_add_(0, source, moments.abs())
        counts = torch.zeros_like(row).index_add_(0, source, torch.ones_like(mass))
        suspect = _cancelling_sums(out, magnitude, counts, precision.eps).any(dim=1)
        tiny = ((moments.abs() < precision.tiny) & (flat[target] != 0)).any(dim=1)
        suspect[source[tiny | (weights < precision.tiny)]] = True
        if original is not None and not original.is_floating_point() and original.element_size() >= 8:
            # Even positive labels can cross an output midpoint when converting
            # their low integer bits to binary64 before the weighted sum.
            suspect[source[(flat[target].abs() >= 2**53).any(dim=1)]] = True
        suspect |= (~torch.isfinite(out)).any(dim=1) | ~torch.isfinite(row)
        if bool(suspect.any()):
            rows = torch.nonzero(suspect).flatten()
            selected = suspect[source]
            local = torch.searchsorted(rows, source[selected])
            targets = target[selected]
            values = (
                _numpy(flat[targets])
                if original is None or original.is_floating_point()
                else _numpy(original)[_numpy(targets)]
            )
            raw = _numpy_barycenter(_numpy(local), np.arange(len(values)), _numpy(mass[selected]), values, len(rows))
            out.index_copy_(0, rows, torch.as_tensor(raw, device=labels.device))
    if labels.requires_grad:
        return BarycentricLabels.apply(labels, out, source, target, mass, row, weights)
    return out


class BarycentricLabels(torch.autograd.Function):
    @staticmethod
    def forward(ctx, labels, value, source, target, mass, row, weights):
        ctx.n = len(labels)
        ctx.save_for_backward(source, target, mass, row, weights)
        return value

    @staticmethod
    def backward(ctx, upstream):
        return _BarycentricAdjoint.apply(upstream, ctx.n, *ctx.saved_tensors), None, None, None, None, None, None


class _BarycentricAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, upstream, n, source, target, mass, row, weights):
        ctx.save_for_backward(source, target, mass, row, weights)
        g = upstream[source]
        terms = g * weights[:, None]
        precision = torch.finfo(weights.dtype)
        tiny_weight = weights < precision.tiny
        if bool(tiny_weight.any()):
            from ._torch_power import _BinaryProduct

            # Multiply by the incoming derivative before rounding a tiny ratio.
            m, me = torch.frexp(mass[tiny_weight])
            a, ae = torch.frexp(row[source[tiny_weight]])
            wide = _BinaryProduct.apply(g[tiny_weight], (m / a)[:, None], (me - ae)[:, None])
            terms = terms.index_copy(0, torch.nonzero(tiny_weight).flatten(), wide)
        result = g.new_zeros(n, g.shape[1]).index_add(0, target, terms)
        with torch.no_grad():
            magnitude = torch.zeros_like(result).index_add_(0, target, terms.abs())
            counts = g.new_zeros(n).index_add_(0, target, torch.ones_like(weights))
            suspect = _cancelling_sums(result, magnitude, counts, precision.eps) | ~torch.isfinite(result)
            suspect[target[tiny_weight]] = True
            low = (terms.abs() < precision.tiny) & (g != 0)
            arcs, columns = torch.nonzero(low, as_tuple=True)
            suspect[target[arcs], columns] = True
        if bool(suspect.any()):
            result = _recover(result, source, target, mass, upstream, suspect)
        return result

    @staticmethod
    def backward(ctx, direction):
        # The adjoint of the adjoint is the same normalized map. Using the
        # forward projection retains small signed residuals on shared sources.
        return project_labels(direction, *ctx.saved_tensors), None, None, None, None, None, None
