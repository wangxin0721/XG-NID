"""Synthetic counterexamples and an independent least-squares oracle."""
from itertools import product

import numpy as np
import torch
from torch_geometric.data import Batch

from directional_loo_checks import FP, PF, toy
from dpti_replay import check
from xgnid.directional_loo import local_inputs
from xgnid.evidence_scales import EPS, TOL, contrast, intervals, factors, write


def mechanics():
    cases = 0
    error = 0.
    active = []
    for k in (1, 2, 3):
        cube = np.asarray(list(product([0, 1], repeat=k)))
        sign = (-1.)**(k-cube.sum(1))
        lower = np.prod(np.where(cube[None] == 1, cube[:, None], 1), axis=2)[:, :-1]
        grid = np.asarray(list(product([-.7, -.2, 0., .2, .7], repeat=k)))
        expected = np.tanh(.5+cube@grid.T)
        actual, ordinary = contrast(torch.from_numpy(grid[:, :, None]))
        x = actual[:, 0].numpy()
        rem = expected-lower@np.linalg.lstsq(lower, expected, rcond=None)[0]
        error = max(error, float(abs(sign@expected-x).max()),
                    float(abs(rem-np.outer(sign, x)/2**k).max()),
                    float(abs(ordinary[:, 0].numpy()-(expected[-1]-expected[0])).max()))
        check(not (abs(x[(grid==0).any(1)])>TOL).any(), "Nonzero missing factor")
        cases += len(grid)
        active.append(int((abs(x)>EPS).sum()))
    check(error<TOL and active == [4,16,64], "Subset or least-squares identity")
    values = (torch.arange(24).reshape(1,3,8).double()/20-.45).requires_grad_(True)
    out = contrast(values)[0]
    gradient = torch.autograd.grad(out.sum(), values)[0]
    order_gap = (out-contrast(values.flip(1))[0]).abs().max().item()
    check(order_gap>EPS and torch.isfinite(gradient).all() and (gradient.abs().amax(-1)>EPS).all(),
          "Order or gradient failure")
    saturated = contrast(torch.full((1,3,8), 100., dtype=torch.double))[0]
    # Saturating only the non-empty cells leaves a large constant interaction from the anchor.
    check(torch.allclose(saturated, (1-torch.tensor(.5, dtype=torch.double).tanh()).expand_as(saturated)),
          "Saturation counterexample")
    equal = torch.tensor([.1,-.2,.3,-.4,.5,-.6,.7,-.8],dtype=torch.double)
    sizes = torch.arange(1,21)
    owner = torch.repeat_interleave(torch.arange(20), sizes)
    present = torch.ones_like(owner, dtype=torch.bool)
    seq = equal.expand(len(owner), -1)
    repeated = intervals(owner, present, seq, True)
    sums = seq.new_zeros(20,3,8).index_add_(0, owner, repeated.pure)
    for k in (1,2,3):
        expected = (sizes-k+1).clamp_min(0).double()[:, None]*contrast(seq[None, :k])[0]
        error = max(error, (sums[:,k-1]-expected).abs().max().item())
    check(error<TOL and not intervals(owner, ~present, seq, True).pure.any(), "Repeat or empty failure")
    mask = torch.tensor([True, False, True])
    sample = intervals(torch.zeros(3,dtype=torch.long), mask, seq[:3], True)
    check(sample.support.tolist()==[[1,-1,-1],[0,1,-1],[1,1,2]]
          and not sample.pure[1,0].any() and sample.pure[2,2].abs().max()>EPS,
          "Empty middle packet skipped")
    check(write(repeated.pure, repeated.pure, 0)[:,24:].abs().max()==0, "Write channels")
    g = toy(2)
    t = local_inputs(Batch.from_data_list([g]))
    check(t.x[:,3].tolist()==[0.,1.] and t.x[1,4]==1 and not t.x[0,4:].any(),
          "Zero bytes confused with padding")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(44)
        query = torch.nn.Linear(21,16)
        l, z = factors(query, t.x, t.d, t.x[:,4:])
        check(torch.equal(z[0], l[0]) and z[1].abs().max()>EPS, "Invalid fallback")
        _, flat = factors(query, t.x, t.d, torch.full_like(t.x[:,4:], 1/16))
        check(flat[1].abs().max()<=TOL, "Uniform anchor")
    for kind in ("padding", "negative"):
        bad = toy(2)
        if kind == "padding":
            bad["packet"].x[0, -1] = 9
        else:
            for rel in (FP, PF):
                bad[rel].edge_attr[1,3] = -1
        try:
            local_inputs(Batch.from_data_list([bad]))
        except ValueError:
            continue
        raise ValueError("Invalid data accepted")
    return dict(passed=True, cases=cases, active=active, max_error=error, order_gap=order_gap,
                repeated_lengths=20, gradient=True, saturation_constant=float(saturated[0,0]), updates=0)
