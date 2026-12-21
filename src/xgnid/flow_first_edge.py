"""First-edge decomposition on the original, train-only permutation support."""
import torch

from . import flow_permutation as k
from .flow_behavior import require
from .flow_edge_deviation import record_max

ARMS = tuple('L'+str(i) for i in range(7))
MODES = ('no_mu', 'given_mu', 'first')
PRIOR = {'L0':'K3', 'L1':'K9', 'L6':'K1'}
WIDTH = {**k.j.WIDTH, 'first': k.j.WIDTH['no_mu']+4}
FITTED = ('L0','L1','L6','L3','L4','L5')
CONTROLS = ('L3','L0','L4','L5')


def direct(values):
    """Explicit ordered draws over distinct tail indices. Tied values keep multiplicity."""
    tail = values[:, 1:]
    n = tail.shape[1]
    require(n >= 2, 'Need at least two tail packets')
    first = (values[:, :1] - tail).abs().mean(1)
    spread = (tail[:, :, None] - tail[:, None, :]).abs().sum((1,2))/(n*(n-1))
    return first, spread


def decompose(block, errors):
    """Return the two contributions to S and the scalar delta for a donor swap."""
    n = block.shape[1]
    code = block[:, :, :4].argmax(2)
    basis = k.geometry(code)
    # Distances are translation invariant. Absolute first size comes from the graph elsewhere.
    values = (torch.cat((code[:, :1]//2, code%2), 1).double(),
              torch.cat((torch.zeros_like(block[:, :1, 5]), block[:, :, 5].cumsum(1)), 1))
    first, tail = [], []
    for c, start, a, ref in k.edge.channels(block):
        phi = basis[:, start:, c, 1:]
        if c < 2:
            f, t = direct(values[c])
            first.append(f)
            tail.append(t)
            record_max(errors, 'first_'+str(c), ref[:,0]-f)
            record_max(errors, 'tail_'+str(c), ref[:,1:]-t[:,None])
            adjustment = -phi[:,0]*(f-t)[:,None]/n
        else:
            adjustment = torch.zeros_like(phi[:,0])
            record_max(errors, 'flat_timing', ref-ref[:, :1])
        signed = ((a-ref)[:,:,None]*phi).mean(1)
        centered = (k.edge.centered(a)[:,:,None]*phi).mean(1)
        record_max(errors, 'identity_'+str(c), signed-centered-adjustment)
    weight = -basis[:,0,:2,1:]/n
    f, t = torch.stack(first,1), torch.stack(tail,1)
    return weight, f, t


def construct(n, meta, complete, inputs):
    """Keep K3/K9/K1 exactly, including reduction order. Derive the new views independently."""
    base, peaks, _, previous = k.construct(n,meta,complete,inputs)
    mapping = inputs[4]
    matched = mapping >= 0
    rank = matched.long().cumsum(0)-1
    count = int(matched.sum())
    local = base[:,[3,9,3,3,3,3,1]].clone()
    del base
    errors = {}
    weights = local.new_zeros((count,2,5))
    first = local.new_zeros((count,2))
    tail = torch.zeros_like(first)
    activity = local.new_zeros((len(n),2))
    for length, indices, block in k.edge.blocks(meta,n,complete):
        for at in range(0,len(indices),512):
            sl = slice(at,at+512)
            i = indices[sl]
            w,f,t = decompose(block[sl], errors)
            activity[i] = (w*(f-t).unsqueeze(-1)).abs().amax(2)
            use = matched[i]
            row = rank[i[use]]
            weights[row],first[row],tail[row] = w[use],f[use],t[use]
    delta = first-tail
    donor = rank[mapping[matched]]
    require(torch.equal(donor.sort().values,torch.arange(count)), 'Invalid donor rank')
    ix = k.j.SIGNED[:10]
    for arm,scalar in ((2,delta),(3,first),(4,-tail),(5,delta[donor])):
        local[:,arm,ix] += (weights*scalar.unsqueeze(-1)).flatten(1)
    record_max(errors,'L2_features',local[:,2]-local[:,1])
    record_max(errors,'timing_signed',local[:,:,23:28]-local[:,0:1,23:28])
    record_max(errors,'linear_sum',local[:,3]+local[:,4]-local[:,0]-local[:,2])
    record_max(errors,'active',activity[matched]-
               (local[:,1,ix]-local[:,0,ix]).reshape(count,2,5).abs().amax(2))
    require(torch.isfinite(local).all() and not activity[~inputs[-1][:,0]].any(), 'Invalid support')
    require(torch.equal(local[:,1,k.j.SIGNED],local[:,6,k.j.SIGNED]), 'L6 signed path drift')
    return local, peaks, activity, dict(max_abs_error=errors, previous=previous,
                                        tolerance=k.edge.TOL, checked=int(inputs[-1][:,0].sum()))


def probe(public, local, fit, held, fitting_labels, anchors):
    """No C labels. L2 uses the L1 coefficients and normalizer, never a separate fit."""
    require(fit.dtype == held.dtype == torch.bool and torch.equal(~fit,held) and held.any()
            and local.shape == (len(fit),len(ARMS),33) and set(public)==set(MODES)
            and fitting_labels.shape==(int(fit.sum()),) and fitting_labels.unique().numel()==8,
            'Probe scope or width')
    labels = torch.nn.functional.one_hot(fitting_labels,8).double()
    center = labels.mean(0)
    scores, info = {}, {}
    for mode in MODES:
        x = public[mode]
        require(x.shape==(len(fit),WIDTH[mode]-33) and torch.isfinite(x).all(),'Shared features')
        mean, scale = k.standardize(x[fit])
        info[mode] = dict(shared_rank=k.rank((x[fit]-mean)/scale), local={})
        scores[mode] = {}

    def solve(mode, arm):
        idx = ARMS.index(arm)
        shared = public[mode]
        z = torch.cat((shared,local[:,idx]),1)
        mean, scale = k.standardize(z[fit])
        X = (z[fit]-mean)/scale
        beta = k.b.ridge(X,labels-center)
        out = center + ((z[held]-mean)/scale) @ beta
        require(torch.isfinite(out).all(), 'Nonfinite diagnostic scores')
        tab = info[mode]
        block = X[:,shared.shape[1]:]
        tab['local'][arm] = dict(rank=k.rank(block), incremental=k.rank(X)-tab['shared_rank'])
        scores[mode][arm] = out.argmax(1)
        if arm=='L1':
            alt = torch.cat((shared[held], local[held,2]),1)
            z2 = center + ((alt-mean)/scale) @ beta
            record_max(tab,'L2_score_error',z2-out)
            scores[mode]['L2'] = z2.argmax(1)
            require(torch.equal(scores[mode]['L2'], scores[mode]['L1']), 'L1/L2 prediction drift')

    for mode in k.j.WIDTH:
        for arm,old in PRIOR.items():
            solve(mode,arm)
            require(scores[mode][arm].tolist()==anchors[mode][old], 'K replay drift '+mode+old)
    for mode in MODES:
        for arm in FITTED:
            if arm not in scores[mode]:
                solve(mode,arm)
    return {m:torch.stack([scores[m][a] for a in ARMS],1) for m in MODES}, info
