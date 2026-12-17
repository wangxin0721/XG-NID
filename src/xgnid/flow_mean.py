"""Controlled J0--J4 edge features. Construction has no access to class labels."""
import torch

from . import flow_behavior as behavior
from . import flow_edge_deviation as edge
from .flow_edge_message import geometry, encode
from .flow_behavior import require

ARMS = ('J0', 'J1', 'J2', 'J3', 'J4')
CONTROLS = ('J2', 'J3')
DECISIONS = ARMS + ('fixed.J2', 'fixed.J3')
WIDTH = {'no_mu': 144, 'given_mu': 147}
# 3 absolute means followed by [channel, signed/absolute, nonconstant basis].
SIGNED = [3 + 10*k + j for k in range(3) for j in range(5)]


def public_inputs(flow, n, valid, null, target, mu):
    base = (flow.sign()*flow.abs().log1p(), torch.nn.functional.one_hot(n, 20).double(),
            valid.double(), null)
    return {'no_mu': torch.cat((*base, target), 1),
            'given_mu': torch.cat((*base, mu, target), 1)}


def residuals(observed, reference, template, baselines, errors):
    """The three baselines are length, donor and receiver, in that order."""
    x = observed-reference
    u = x-template
    conditioned = x[:, :, None]-baselines[:, None, :]-template[:, :, None]
    mean = x.mean(1, keepdim=True)-baselines
    edge.record_max(errors, 'mean', conditioned.mean(1)-mean)
    edge.record_max(errors, 'energy', conditioned.square().mean(1)-mean.square()-
                    (edge.centered(x)-template).square().mean(1, keepdim=True))
    return torch.cat((observed[:, :, None], x[:, :, None], conditioned, u[:, :, None]), 2)


def summarize_block(codes, values, errors):
    """Use the same basis and mask in every arm. Last slice has no Flow offset."""
    basis = geometry(codes)
    require(values.shape == (*codes.shape, 6, 3) and
            not values.masked_select(basis[:, :, None, :, 0] == 0).any(), 'Masked position contributes')
    pieces = []
    for v in values.unbind(2):
        _, pooled = encode(torch.stack((v, v.abs()), -1), basis)
        pieces.append(pooled)
    features = torch.stack(pieces[:5], 1)
    canonical = pieces[-1][:, None, SIGNED]
    edge.record_max(errors, 'signed', features[:, 2:, SIGNED]-canonical)
    # A constant offset times a centered context is zero on average. Avoid letting
    # a nearly constant column magnify the floating-point subtraction order.
    features[:, 2:, SIGNED] = canonical
    return features


def construct(n, meta, complete, folds, donor, mu, length, valid):
    """Compact B/C rows, retaining exactly the registered internal order."""
    match = donor >= 0
    receivers = torch.where(match)[0]
    require(len(receivers) and (folds[match] >= 3).all() and
            torch.equal(donor[match].sort().values, receivers) and
            torch.equal(folds[match],folds[donor[match]]) and (receivers != donor[match]).all() and
            torch.equal(n[match],n[donor[match]]) and torch.equal(valid,behavior.masks(n,complete)) and
            valid[match,0].all(), 'Invalid donors or masks')
    rank = match.long().cumsum(0)-1
    out = mu.new_zeros((len(receivers),5,33))
    baselines = torch.stack((length[match], mu[donor[match]], mu[match]), 2)
    require(torch.isfinite(baselines).all() and not baselines[~valid[match]].any(), 'Invalid expectations')
    seen = torch.zeros(len(receivers),dtype=torch.bool)
    errors, fits = {}, []
    for size, idx, block in edge.blocks(meta,n,complete):
        use, fit = match[idx], folds[idx]<3
        if not use.any():
            continue
        require(fit.any() and not (use & fit).any(), 'Missing or overlapping A reference')
        at = rank[idx[use]]
        require(not seen[at].any(), 'Duplicate eligible rows')
        seen[at] = True
        values = out.new_zeros((len(at),size,6,3))
        for k,offset,obs,ref in edge.channels(block):
            x = obs-ref
            # Only A contributes to the position template and the length baseline.
            template = edge.centered(edge.centered(x)[fit].mean(0,keepdim=True))
            edge.record_max(errors,'length',baselines[at,k,0]-x[fit].mean())
            edge.record_max(errors,'template',template.mean(1))
            values[:,offset:,:,k] = residuals(obs[use],ref[use],template,baselines[at,k],errors)
            fits.append([size,k,int(fit.sum()),len(at)])
        codes = block[use,:,:4].argmax(2)
        for start in range(0,len(at),256):
            part = slice(start,start+256)
            out[at[part]] = summarize_block(codes[part],values[part],errors)
    require(seen.all() and torch.isfinite(out).all(), 'Invalid local features or incomplete pass')
    require(not out[~valid[match,2]][:,:,[2]+list(range(23,33))].any(), 'Short timing response')
    gaps = (out[:,2:4]-out[:,4:5]).abs().amax(2)
    offsets = (baselines[:,:,:2]-baselines[:,:,2:3]).abs().amax(1)
    # The magnitude map is 1-Lipschitz; each centered basis element is bounded by 2.
    require((gaps <= 2*offsets + edge.TOL).all() and not gaps[offsets==0].any(),
            'Input change inconsistent with constant shift')
    return out, baselines, torch.stack((offsets,gaps),2), dict(max_abs_error=errors,templates=fits)


def probes(public, features, fit, evaluate, fitting_labels):
    """Fit on B. The fixed interventions reuse all J4 scaling and weights."""
    require(set(public) == set(WIDTH) and features.shape == (len(fit),5,33) and
            fit.dtype == evaluate.dtype == torch.bool and torch.equal(~fit, evaluate) and evaluate.any()
            and fitting_labels.shape == (int(fit.sum()),) and fitting_labels.unique().numel() == 8,
            'Invalid probe partitions')
    y = torch.nn.functional.one_hot(fitting_labels,8).double()
    center = y.mean(0)
    results = {}
    for mode, width in WIDTH.items():
        shared = public[mode]
        require(shared.shape == (len(fit),width-33), 'Wrong shared width')
        scores = []
        for j in range(len(ARMS)):
            design = torch.cat((shared,features[:,j]),1)
            std, mean = torch.std_mean(design[fit],dim=0,unbiased=False)
            scale = torch.where(std<1e-10,torch.ones_like(std),std)
            beta = behavior.ridge((design[fit]-mean)/scale, y-center)
            scores.append(center+((design[evaluate]-mean)/scale) @ beta)
        # The last arm is J4. No new fitting on the alternative C inputs.
        for j in (2,3):
            alt = torch.cat((shared[evaluate],features[evaluate,j]),1)
            fixed = center+((alt-mean)/scale) @ beta
            unchanged = (features[evaluate,j]==features[evaluate,4]).all(1)
            require(torch.equal(fixed[unchanged],scores[4][unchanged]), 'Fixed-score invariance failed')
            scores.append(fixed)
        all_scores = torch.stack(scores,1)
        require(torch.isfinite(all_scores).all(), 'Nonfinite ridge output')
        results[mode] = all_scores.argmax(2)
    return results
