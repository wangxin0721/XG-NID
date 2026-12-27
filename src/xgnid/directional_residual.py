"""Exact conditional direction contrasts, with the receiver fixed in each graph.

All sums are float64. No weights, all-pairs adjacency, labels or sampled nulls.
The optional views use the same group statistics as the candidate.
"""
from typing import NamedTuple

import torch

from .directional_loo import aggregate, require


class Contrast(NamedTuple):
    linear: torch.Tensor
    pair: torch.Tensor
    unprojected: torch.Tensor
    uncentered: torch.Tensor
    exchangeable: torch.Tensor
    eligible_edge: torch.Tensor
    varied: torch.Tensor
    identity_error: torch.Tensor


def coefficients(n, k, same_layer, x, y):
    """n,k are pairs of endpoint layer counts AFTER deleting receiver i.

    x,y are indicators for sharing i's direction. The first returned kernel
    removes both the constant and first-order projections under fixed margins.
    """
    n1, n2 = n
    k1, k2 = k
    p = k1/n1.clamp_min(1)
    q = k2/n2.clamp_min(1)
    z, w = x-p, y-q
    same = (k1 >= 2) & (n1-k1 >= 2)
    cross = (k1 > 0) & (k1 < n1) & (k2 > 0) & (k2 < n2)
    allowed = torch.where(same_layer, same, cross)
    corr = p*(1-p)/(n1-1).clamp_min(1)+(1-2*p)*(z+w)/(n1-2).clamp_min(1)
    kernel = torch.where(allowed, z*w+torch.where(same_layer, corr, 0.), 0.)
    expected = torch.where(same_layer, p*(k1-1)/(n1-1).clamp_min(1), p*q)
    return kernel, x*y-expected, allowed


def margins(owner, a, d, u, size):
    """Same and opposite totals for each of the two availability strata."""
    count = torch.ones_like(u[:, :1])
    total = aggregate(torch.cat((count, u), 1), 4*owner+2*a+d, 4*size)
    total = total.view(size, 2, 2, -1)
    index = torch.arange(2, device=u.device)[None, :]
    same = total[owner[:, None], index, d[:, None]]
    same = same - (index == a[:, None])[:, :, None]*torch.cat((count, u), 1)[:, None]
    other = total[owner[:, None], index, 1-d[:, None]]
    k, r = same[:, :, 0], other[:, :, 0]
    n = k+r
    sa, sb = same[:, :, 1:], other[:, :, 1:]
    linear = sa-(k/n.clamp_min(1))[:, :, None]*(sa+sb)
    contrast = (k*r/n.clamp_min(1))[:, :, None]*(sa/k.clamp_min(1)[:, :, None] -
                                                 sb/r.clamp_min(1)[:, :, None])
    err = (linear-contrast).abs().amax(2).amax(1)
    linear = torch.where(((k > 0) & (r > 0))[:, :, None], linear, 0.)
    return n, k, linear.sum(1)/n.sum(1, keepdim=True).clamp_min(1).sqrt(), err


def remaining(owner, d, a, src, dst, values, size):
    """Four ordered availability types x four direction roles per receiver.

    Each forward edge contributes to one bin. Both incident lists are removed,
    never spliced. Only the input edges are materialized.
    """
    code = 4*(2*a[src]+a[dst])+2*d[src]+d[dst]
    entry = torch.cat((values.new_ones(len(src), 1), values), 1)
    total = aggregate(entry, owner[src]*16+code, size*16).view(size, 16, -1)
    incident = aggregate(torch.cat((entry, entry)), torch.cat((src*16+code, dst*16+code)),
                         len(d)*16).view(len(d), 16, -1)
    result = (total[owner]-incident).view(len(d), 4, 4, -1)
    freq = result[:, :, :, 0]
    return freq, torch.where(freq[:, :, :, None] > 0, result[:, :, :, 1:], 0.)


def weights(n, k, d, freq, free=False):
    code = torch.arange(4, device=d.device)
    if free:
        n = n.sum(1, keepdim=True).expand(-1, 2)
        k = k.sum(1, keepdim=True).expand(-1, 2)
    left, right = code//2, code % 2
    layer = ((left == right) | free)[None, :, None]
    ends = lambda v: (v[:, left, None], v[:, right, None])
    x = (d[:, None, None] == left).double()
    y = (d[:, None, None] == right).double()
    kernel, simple, allowed = coefficients(ends(n), ends(k), layer, x, y)
    occupied = freq > 0
    maximum = kernel.masked_fill(~occupied, -torch.inf).amax(2)
    minimum = kernel.masked_fill(~occupied, torch.inf).amin(2)
    # For n <= 20 all nonzero rational contrasts are well separated from roundoff.
    spread = (maximum-minimum) > 1e-12
    count = freq.sum(2, keepdim=True).clamp_min(1)
    def center(v):
        return v-(v*freq).sum(2, keepdim=True)/count
    centered = torch.where(spread[:, :, None], center(kernel), 0.)
    return (centered, center(simple), kernel,
            (allowed & occupied).any(2).any(1), spread.any(1))


def pool(w, sums, freq):
    result = (w[:, :, :, None]*sums).sum((1, 2))
    return result/freq.sum((1, 2)).clamp_min(1).sqrt()[:, None]


def check_inputs(t, src, dst, u):
    owner, d = t.owner, t.d
    require(u.ndim == 2 and u.shape[0] == len(d) and torch.isfinite(u).all()
            and torch.isfinite(t.x).all() and ((d == 0) | (d == 1)).all()
            and ((t.x[:, 3] == 0) | (t.x[:, 3] == 1)).all(), "Invalid sender or direction")
    require(torch.equal(src, torch.where(owner[1:] == owner[:-1])[0])
            and torch.equal(dst, src+1), "Expected complete chronological chain")
    require(len(d) > 0 and owner[0] == 0 and owner[-1] == len(t.flow)-1
            and ((owner.diff() >= 0) & (owner.diff() <= 1)).all(), "Graph order")


def edge_features(u, src, dst):
    return u[src]*u[dst].roll(1, dims=1)


def residuals(t, src, dst, u, *, diagnostics=False, meta=None, shifted=None):
    """u is the existing local sender, before all graph propagation and pooling."""
    check_inputs(t, src, dst, u)
    a, d, g, size = t.x[:, 3].long(), t.d, t.owner, len(t.flow)
    u = u.double()
    n, k, first, error = margins(g, a, d, u, size)
    edge = edge_features(u, src, dst)
    if diagnostics:
        require(meta.shape == shifted.shape == u.shape and torch.isfinite(meta).all()
                and torch.isfinite(shifted).all(), "Diagnostic sender shape")
        edge = torch.cat((edge, edge_features(u, dst, src), edge_features(meta.double(), src, dst),
                          edge_features(shifted.double(), src, dst)), 1)
    freq, sums = remaining(g, d, a, src, dst, edge, size)
    w, simple, raw, allowed, active = weights(n, k, d, freq)
    pair = pool(w, sums, freq)
    width = u.size(1)
    items = sums[:, :, :, :width]
    result = Contrast(first, pair[:, :width], pool(simple, items, freq), pool(raw, items, freq),
                      ((k > 0) & (k < n)).any(1), allowed, active, error)
    if not diagnostics:
        return result
    rev, masked, moved = pair[:, width:].split(width, 1)
    free = pool(weights(n, k, d, freq, free=True)[0], items, freq)
    changed_a = margins(g, a, d, shifted.double(), size)[2]
    return result, dict(reverse=rev, metadata=masked, free=free, shifted=moved, shifted_a=changed_a)


def inject(block, t, base, contrast, scale=1.):
    """A tied linear write on the same query preserves the null projection."""
    q = block.query_value(t)
    return base+scale*block.output(q*contrast.to(q.dtype))
