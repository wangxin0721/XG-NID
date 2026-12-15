"""Shared pre-D32 residual and training-only 2x2 objectives. No optimizer."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ('G0', 'G1', 'G2', 'G3', 'G4')
TAU = .2
ATOL = 1e-5


class PairMessage(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(42).get_state())
            self.flow = nn.Linear(64, 16)
            self.packet = nn.Linear(70, 16)
            self.out = nn.Linear(16, 64, bias=False)

    def encode(self, flow, windows, lengths):
        if lengths.shape != (len(flow),) or int(lengths.sum()) != len(windows) or (lengths < 0).any():
            raise ValueError('Invalid one-step packing')
        u = self.flow(flow).tanh()
        v = F.gelu(self.packet(windows))
        v = torch.segment_reduce(v, 'sum', lengths=lengths) / lengths.clamp_min(1)[:, None]
        return u, v

    def message(self, u, v, cross=True):
        return self.out(u + v + u*v if cross else u + v)

    def forward(self, flow, windows, lengths):
        return self.message(*self.encode(flow, windows, lengths))


class Correction(nn.Module):
    """The label-free classification path and the auxiliary use the same live parameters."""
    def __init__(self):
        super().__init__()
        self.live = PairMessage()
        self.initial = deepcopy(self.live).requires_grad_(False).eval()

    def forward(self, flow, windows, lengths):
        with torch.no_grad():
            ref = self.initial(flow, windows, lengths)
        delta = self.live(flow, windows, lengths) - ref
        return torch.where((lengths > 0)[:, None], delta, torch.zeros_like(delta))


def class_directions(fusion, flow, packet):
    """Frozen, label-independent linearization, one common row per class."""
    p = packet.detach().requires_grad_(True)
    z = fusion(flow.detach(), p)[0]
    margins = (8*z - z.sum(dim=1, keepdim=True))/7
    directions = torch.stack([torch.autograd.grad(col.sum(), p, retain_graph=k < 7)[0].mean(0)
                              for k, col in enumerate(margins.unbind(1))])
    norms = directions.norm(dim=1)
    if not (torch.isfinite(norms).all() and (norms > 1e-8).all()):
        raise ValueError('Undefined D32 class direction')
    return F.normalize(directions), norms


def four_scores(module, u, v, q, cross=True):
    """[i,j] halves. All four entries share q. No mismatched pair enters D32."""
    if len(u) != 2*len(q) or u.shape != v.shape or q.shape != (len(q), 64):
        raise ValueError('Pairs need two equal halves and one common class direction')
    a, b = u.chunk(2)
    c, d = v.chunk(2)
    return torch.stack([(module.message(x, y, cross)*q).sum(1)
                        for x, y in ((a, c), (a, d), (b, c), (b, d))], 1)


def mixed(scores):
    ii, ij, ji, jj = scores.unbind(1)
    return (ii - ij) + (jj - ji)


def direct(module, u, v, q):
    a, b = u.chunk(2)
    c, d = v.chunk(2)
    return (module.out((a-b)*(c-d))*q).sum(1)


def auxiliary(arm, scores, signs=None):
    if arm == 'G2':
        ii, ij, ji, jj = scores.unbind(1)
        margins = torch.stack((ii-ij, jj-ji, ii-ji, jj-ij), 1)
        return F.softplus(-margins / TAU).mean()
    if arm not in ('G3', 'G4'):
        raise ValueError('Only G2-G4 have an auxiliary term')
    gap = mixed(scores)
    if arm == 'G4':
        if signs is None or signs.shape != gap.shape or not torch.all(signs.abs() == 1):
            raise ValueError('Missing fixed +/- orientation')
        gap = gap*signs
    elif signs is not None:
        raise ValueError('G3 always uses real correspondence')
    return F.softplus(-gap / (2*TAU)).mean()
