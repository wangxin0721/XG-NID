"""Position-dependent behavior in complete, forward packet chains (train-only diagnostics)."""
import math

import torch

from . import flow_behavior as prior
from .flow_behavior import CHANNELS, require

SHAPES = ('broadcast', 'template', 'swap', 'reverse', 'aligned')
ARMS = ('global', 'raw', 'length') + SHAPES
TOL = 1e-9
ACTIVE = 1e-5


def local_reference(values, fixed_first):
    """Observed distance and its expectation at EACH position, sampling without replacement."""
    observed = values.diff(dim=1).abs()
    tail = values[:, 1:] if fixed_first else values
    # With the first position fixed, only the first edge has a distinct reference.
    _, interior = prior.expectation(tail, False)
    ref = interior[:, None].expand_as(observed).clone()
    if fixed_first:
        ref[:, 0] = (values[:, :1] - tail).abs().mean(1)
    return observed, ref


def channels(block):
    """block [flows, n, 7] is in validated edge order. Return (channel, edge offset, a, b)."""
    n = block.shape[1]
    require(block.ndim == 3 and block.shape[2] == 7 and 2 <= n <= 19, 'Invalid edge block')
    codes = block[:, :, :4].argmax(2)
    require((block[:, :-1, 6] == 1).all() and (block[:, -1, 6] == 0).all()
            and torch.equal(codes[:, :-1] % 2, codes[:, 1:] // 2), 'Broken edge chain')
    direction = torch.cat((codes[:, :1] // 2, codes % 2), 1).double()
    size = torch.cat((torch.zeros_like(block[:, :1, 5]), block[:, :, 5].cumsum(1)), 1)
    yield 0, 0, *local_reference(direction, True)
    yield 1, 0, *local_reference(size, True)
    if n >= 3:
        # Difference between two interarrival gaps belongs to the later edge.
        yield 2, 1, *local_reference(block[:, :, 4], False)


def blocks(meta, n, complete):
    offset = n.cumsum(0) - n
    for length in range(2, 20):
        idx = torch.where((n == length) & complete)[0]
        if len(idx):
            block = meta[offset[idx, None] + torch.arange(length)].double()
            yield length, idx, block


def centered(x):
    return x - x.mean(1, keepdim=True)


def fit_positions(flow, z, fit, random_weights):
    """Only fit rows enter statistics or targets. Predict a zero-mean profile per flow."""
    require(fit.any() and z.ndim == 2 and z.shape[1] >= 2, 'Missing position fit for length')
    logged = flow.sign() * flow.abs().log1p()
    u = prior.scale(logged, fit).clamp(-6, 6)
    design = torch.cat((u, torch.tanh(u @ random_weights)), 1)
    design -= design[fit].mean(0)
    template = z[fit].mean(0, keepdim=True)
    beta = prior.ridge(design[fit], z[fit] - template)
    return centered(template), centered(design @ beta)


def profiles(template, delta, donor_idx):
    """Cyclic control comes from a different group. Reverse the increment only."""
    return (torch.zeros_like(delta), template.expand_as(delta), template + delta[donor_idx],
            template + delta.flip(1), template + delta)


def record_max(errors, key, diff):
    val = float(diff.abs().max())
    require(math.isfinite(val) and val <= TOL, key + ' error ' + str(val))
    errors[key] = max(errors.get(key, 0.), val)


def edge_statistics(flow, n, meta, complete, folds, mapping, actual, null, mu, length, valid):
    """Return per-flow diagnostics. Only compute donor-dependent values for matched B/C."""
    N = len(n)
    amplitude = flow.new_zeros((N, len(CHANNELS), len(ARMS)))
    mse = flow.new_zeros((N, len(CHANNELS), len(SHAPES)))
    changed = flow.new_zeros((N, len(CHANNELS), 2))
    used = torch.zeros_like(valid)
    target = actual - null
    rand = torch.randn(82, 128, dtype=torch.double,
                       generator=torch.Generator().manual_seed(42)) / math.sqrt(82)
    errors, fits = {}, []
    matched = mapping >= 0
    for size, idx, block in blocks(meta, n, complete):
        fit, selected = folds[idx] < 3, matched[idx]
        require(not (fit & selected).any(), 'Reference row in probe data')
        receiver = idx[selected]
        local_donor = torch.searchsorted(receiver, mapping[receiver])
        require(torch.equal(local_donor.sort().values, torch.arange(len(receiver))) and
                torch.equal(receiver[local_donor], mapping[receiver]), 'Partner length or multiplicity')
        for k, offset, obs, ref in channels(block):
            require(obs.shape[1] + offset == size and valid[idx, k].all(), 'Position alignment')
            x = obs - ref
            record_max(errors, 'observed', obs.mean(1) - actual[idx, k])
            record_max(errors, 'reference', ref.mean(1) - null[idx, k])
            record_max(errors, 'target', x.mean(1) - target[idx, k])
            z = centered(x)
            record_max(errors, 'constant_shift', centered(x - mu[idx, k, None]) - z)
            if not len(receiver):
                continue
            template, delta = fit_positions(flow[idx], z, fit, rand)
            fits.append(dict(channel=CHANNELS[k], windows=size, valid_positions=size-offset,
                             fit=int(fit.sum()), matched=len(receiver)))
            shapes = profiles(template, delta[selected], local_donor)
            raw, base = x[selected], mu[receiver, k, None]
            whole = target[receiver, k] - mu[receiver, k]
            amp = [whole.abs(), raw.abs().mean(1), (raw - length[receiver, k, None]).abs().mean(1)]
            for j, shape in enumerate(shapes):
                r = raw - base - shape
                energy = (z[selected] - shape).square().mean(1)
                record_max(errors, 'shape_zero_mean', shape.mean(1))
                record_max(errors, 'mean_residual', r.mean(1) - whole)
                record_max(errors, 'energy', r.square().mean(1) - whole.square() - energy)
                amp.append(r.abs().mean(1))
                mse[receiver, k, j] = energy
            amplitude[receiver, k] = torch.stack(amp, dim=1)
            require((amplitude[receiver, k, 3:] >= amp[0][:, None] - TOL).all(), 'Triangle inequality')
            for j, name in enumerate(('swap', 'reverse')):
                changed[receiver, k, j] = (shapes[-1] - shapes[SHAPES.index(name)]).abs().amax(1)
            used[receiver, k] = True
    require(torch.equal(used, valid & matched[:, None]), 'Missing or duplicated eligible rows')
    require(all(torch.isfinite(v).all() for v in (amplitude, mse, changed)), 'Nonfinite profile')
    return amplitude, mse, changed, dict(max_abs_error=errors, position_fits=fits, tolerance=TOL)


def probes(flow, n, valid, null, target, mu, amplitude, fit, evaluate, fit_labels):
    """Identical v1 coordinates and B-only scaling. Exactly three extra coordinates per arm."""
    require(len(fit_labels) == int(fit.sum()) and not (fit & evaluate).any()
            and evaluate.any() and len(torch.unique(fit_labels)) == 8, 'Probe split')
    y = torch.nn.functional.one_hot(fit_labels, 8).double()
    center = y.mean(0)
    logged = flow.sign() * flow.abs().log1p()
    common = torch.cat((logged, torch.nn.functional.one_hot(n, 20).double(),
                        valid.double(), null, mu, target), 1)
    predictions = []
    for j in range(len(ARMS)):
        design = prior.scale(torch.cat((common, amplitude[:, :, j]), 1), fit)
        beta = prior.ridge(design[fit], y - center)
        scores = center + design[evaluate] @ beta
        require(torch.isfinite(scores).all(), 'Nonfinite class scores')
        predictions.append(scores.argmax(1))
    return torch.stack(predictions, 1)

def partition(ids, groups, n, complete):
    require(len(set(ids)) == len(ids) == len(groups) == len(n) and all(groups), 'Training IDs or groups')
    folds = torch.tensor([prior.fold(g) for g in groups])
    mapping = prior.donors(ids, groups, torch.where(complete, n, 0), folds)
    match = mapping >= 0
    recv = torch.where(match)[0]
    require(torch.equal(mapping[recv].sort().values, recv) and
            torch.equal(folds[recv], folds[mapping[recv]]) and torch.equal(n[recv], n[mapping[recv]])
            and all(groups[i] != groups[j] for i, j in zip(recv.tolist(), mapping[recv].tolist())),
            'Wrong matched cohort')
    plan = {}
    valid = prior.masks(n, complete)
    for key, sel in (('A', folds < 3), ('B', folds == 3), ('C', folds == 4)):
        indices = torch.where(sel)[0].tolist()
        plan[key] = dict(n=len(indices), groups=len({groups[i] for i in indices}),
                         ids_sha=prior.digest('|'.join(ids[i] for i in indices)),
                         eligible=valid[sel].sum(0).tolist(), matched=int((match & sel).sum()),
                         unmatched=int((valid[:, 0] & ~match & sel).sum()) if key != 'A' else None)
    require(sum(v['groups'] for v in plan.values()) == len(set(groups)), 'Group crossed partitions')
    return folds, mapping, plan
