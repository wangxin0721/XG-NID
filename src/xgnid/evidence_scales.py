"""Anchored interactions on true one-, two- and three-packet intervals."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

EPS = 1e-7
TOL = 1e-10
SHIFTS = (0, 1, 3)


class Windows(NamedTuple):
    pure: torch.Tensor       # [ending packet, k-1, channel]
    ordinary: torch.Tensor
    support: torch.Tensor    # number of observed content endpoints, -1 if no interval


def contrast(x):
    """Mixed difference over endpoint switches, with evidence type held fixed."""
    k = x.shape[1]
    if x.ndim != 3 or not 1 <= k <= 3:
        raise ValueError("Expected [windows, 1..3, channels]")
    # Expand the cube in binary order. Reduce along each switch by differencing.
    sums = x.new_full((len(x), 1, x.size(-1)), .5)
    for j in range(k):
        v = x[:, j:j+1].roll(SHIFTS[j], -1)
        sums = torch.cat((sums, sums+v), 1)
    vals = sums.tanh()
    ordinary = vals[:, -1]-vals[:, 0]
    for _ in range(k):
        vals = vals[:, 1::2]-vals[:, ::2]
    return vals[:, 0], ordinary


def intervals(owner, filled, values, content):
    """A graph-boundary guard. Caller must first verify the chronological links."""
    if (owner.ndim != 1 or not len(owner) or filled.shape != owner.shape
            or filled.dtype != torch.bool or values.shape != (len(owner), 8)
            or (owner[1:] < owner[:-1]).any() or not torch.isfinite(values).all()):
        raise ValueError("Invalid interval inputs")
    pure = values.new_zeros((len(owner), 3, 8))
    ordinary = torch.zeros_like(pure)
    support = owner.new_full((len(owner), 3), -1)
    for j in range(3):
        if len(owner) <= j:
            break
        start = torch.where(owner[:len(owner)-j] == owner[j:])[0]
        pos = start[:, None]+torch.arange(j+1, device=owner.device)
        count = filled[pos].long().sum(1)
        support[start+j, j] = count
        if content:
            pos = pos[count > 0]
        if len(pos):
            end = pos[:, -1]
            pure[end, j], ordinary[end, j] = contrast(values[pos])
    return Windows(pure, ordinary, support)


def factors(query, x, direction, histogram):
    """No context, graph convolution, normalization across packets or flow query."""
    layout = torch.cat((x[:, :4].double(), x.new_zeros(len(x), 16).double(),
                        direction[:, None].double()), 1)
    weight = query.weight[:8].double()
    offset = F.linear(layout, weight, query.bias[:8].double())
    center = (.5*weight[:, -1]+query.bias[:8].double()).tanh()
    structure = offset.tanh()-center
    observed = (offset+F.linear(histogram.double().contiguous(), weight[:, 4:20])).tanh()
    uniform = (offset+weight[:, 4:20].mean(1)).tanh()
    return structure, torch.where(x[:, 3:4].bool(), observed-uniform, structure)


def write(layout, payload, depth=3):
    if not 0 <= depth <= 3 or layout.shape != payload.shape or layout.shape[1:] != (3, 8):
        raise ValueError("Invalid write shape or scale")
    return F.pad(torch.cat((layout.flatten(1), payload[:, :depth].flatten(1)), 1),
                 (0, 40-8*depth)).float()


def scalar_residual(pure, ordinary):
    """Best scalar fit per window, including the zero-reference case."""
    denom = ordinary.square().sum(-1, keepdim=True)
    scale = (ordinary*pure).sum(-1, keepdim=True)/denom.clamp_min(1e-100)
    return pure-scale*ordinary
