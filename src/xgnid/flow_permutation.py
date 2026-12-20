"""Train-only permutation reference controls. Labels never enter message construction."""
import math

import numpy as np
import torch

from . import flow_behavior as b, flow_edge_deviation as edge, flow_mean as j
from .flow_behavior import require
from .flow_edge_message import geometry, encode

ARMS = ('K0', 'K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8', 'K9', 'K10')
CONTROLS = ('K0', 'K2', 'K3', 'K4', 'K5', 'K6')
SWAPS = ('K3', 'K6', 'K7')
DECISIONS = ARMS + tuple('fixed.' + k for k in SWAPS)
MAG = [i + 5 for i in j.SIGNED]
CUT = 1e-10


def summarize_block(codes, observed, ref, position, donor, errors):
    """One common set of edge positions. All invalid channel slots must already be zero."""
    basis = geometry(codes)
    for value in (observed, ref, position, donor):
        require(value.shape == (*codes.shape, 3) and torch.isfinite(value).all()
                and not value[basis[..., 0] == 0].any(), 'Invalid value or mask')
    require((observed >= 0).all(), 'Negative distance')
    support = basis[..., 0]

    def center(v):
        return v.sum(1, keepdim=True) / support.sum(1, keepdim=True).clamp_min(1)

    def read(v, magnitude=None):
        z = torch.stack((v, v.abs() if magnitude is None else magnitude), -1)
        return encode(z, basis)[1]

    x = observed - ref
    raw = read(observed)
    real = read(x)
    own = read(observed - support * center(observed))
    pos = read(observed - position)
    square = read(observed, observed.square())
    other = read(observed - donor)
    flat = read(observed - support * center(ref))
    edge.record_max(errors, 'raw_duplicate', raw[:, j.SIGNED] - raw[:, MAG])
    edge.record_max(errors, 'timing_flat', flat[:, [2]+list(range(23,33))] -
                    real[:, [2]+list(range(23,33))])
    for alt in (own, square, flat):
        edge.record_max(errors, 'constant_center', alt[:, j.SIGNED] - raw[:, j.SIGNED])
        alt[:, j.SIGNED] = raw[:, j.SIGNED]
    # K2 and K8 have only S. K9/K10 retain the exact same S as K1.
    unique, sign = torch.zeros_like(raw), torch.zeros_like(raw)
    unique[:, j.SIGNED], sign[:, j.SIGNED] = raw[:, j.SIGNED], real[:, j.SIGNED]
    hybrid, hybrid_donor = own.clone(), other.clone()
    for v in (hybrid, hybrid_donor):
        v[:, j.SIGNED] = real[:, j.SIGNED]
    features = torch.stack((raw, real, unique, own, pos, square, other, flat, sign,
                            hybrid, hybrid_donor), 1)
    return features


def construct(n, meta, complete, inputs):
    """Report edge activity even for A. Only matched B/C enter the diagnostic features."""
    ids, groups, _, folds, mapping, _, actual, null, valid = inputs
    require(torch.equal(valid, b.masks(n, complete)) and len(ids) == len(n), 'Invalid eligibility')
    matched = mapping >= 0
    recv = torch.where(matched)[0]
    partners = mapping[recv]
    require(len(recv) and (folds[recv] >= 3).all() and valid[recv, 0].all()
            and torch.equal(partners.sort().values, recv) and torch.equal(n[recv], n[partners])
            and torch.equal(folds[recv], folds[partners])
            and all(groups[r] != groups[d] for r,d in zip(recv.tolist(), partners.tolist())),
            'Invalid donor pairing')
    features = actual.new_zeros((len(recv), len(ARMS), 33))
    peaks = torch.zeros_like(actual)
    errors, counts = {}, []
    ranks = matched.long().cumsum(0) - 1
    covered = torch.zeros_like(matched)
    # With two retained packets and the first fixed, only the observed pair exists.
    single = (n == 1) & complete
    if single.any():
        item = meta[(n.cumsum(0) - n)[single]].double()
        code = item[:, :4].argmax(1)
        endpoints = (torch.stack((code // 2, code % 2), dim=1).double(),
                     torch.stack((torch.zeros_like(item[:, 5]), item[:, 5]), dim=1))
        for values in endpoints:
            obs = values.diff(dim=1).abs().squeeze(1)
            only = (values[:, :1] - values[:, 1:]).abs().mean(1)
            edge.record_max(errors, 'one_window', obs - only)
    for length, idx, block in edge.blocks(meta, n, complete):
        fit, take = folds[idx] < 3, matched[idx]
        require(fit.any() and not (fit & take).any(), 'Missing or overlapping A centers')
        locals_ = torch.where(take)[0]
        current = idx[take]
        p = torch.searchsorted(idx, mapping[current])
        require(torch.equal(idx[p], mapping[current]), 'Donor is outside the block')
        a = actual.new_zeros((len(current), length, 3))
        ref, donor, pos = [torch.zeros_like(a) for _ in range(3)]
        for k, start, obs, base in edge.channels(block):
            edge.record_max(errors, 'observed', obs.mean(1)-actual[idx,k])
            edge.record_max(errors, 'null', base.mean(1)-null[idx,k])
            peaks[idx,k] = (obs-base).abs().amax(1)
            a[:,start:,k], ref[:,start:,k] = obs[take], base[take]
            pos[:,start:,k], donor[:,start:,k] = obs[fit].mean(0), base[p]
            counts.append([length, k, int(fit.sum()), len(current)])
        code = block[locals_,:,:4].argmax(2)
        for start in range(0, len(current), 256):
            s = slice(start, start+256)
            features[ranks[current[s]]] = summarize_block(code[s], a[s], ref[s], pos[s], donor[s], errors)
        covered[idx] = True
    require(torch.equal(covered, valid[:,0]) and torch.isfinite(features).all()
            and not peaks[~valid].any(), 'Incomplete coverage')
    require(not features[~valid[recv,2]][:,:,[2]+list(range(23,33))].any(), 'Invalid timing')
    edge.record_max(errors, 'raw_means', features[:,0,:3] -
                    (null[recv] + (actual[recv]-null[recv])))
    diffs = (features[:,[ARMS.index(k) for k in SWAPS]] - features[:,1:2]).abs().amax(2)
    return features, peaks, diffs, dict(max_abs_error=errors, centers=counts,
                                       single_windows_checked=int(single.sum()), tolerance=edge.TOL)


def rank(x):
    s = np.linalg.svd(x.numpy(), compute_uv=False)
    return int((s > CUT * s.max()).sum())


def standardize(x):
    std, mean = torch.std_mean(x, dim=0, unbiased=False)
    return mean, torch.where(std < CUT, torch.ones_like(std), std)


def probe(public, features, fit, held, fitting_labels, anchors):
    """Closed-form diagnostic only. The API takes labels for B and no labels for C."""
    require(held.dtype == fit.dtype == torch.bool and torch.equal(~fit, held) and held.any()
            and features.shape == (len(fit), len(ARMS), 33) and set(public) == set(j.WIDTH)
            and fitting_labels.shape == (int(fit.sum()),) and fitting_labels.unique().numel() == 8,
            'Probe dimensions or partition')
    labels = torch.nn.functional.one_hot(fitting_labels, 8).double()
    center = labels.mean(0)
    y = labels-center
    design, diagnostics, scores = {}, {}, {}
    for mode, shared in public.items():
        require(shared.shape == (len(fit), j.WIDTH[mode]-33), 'Public width')
        avg, scale = standardize(shared[fit])
        diagnostics[mode] = dict(shared_rank=rank((shared[fit]-avg)/scale), local={})
        design[mode], scores[mode] = shared, {}

    def solve(mode, arm):
        shared = design[mode]
        width = shared.shape[1]
        z = torch.cat((shared, features[:,ARMS.index(arm)]), dim=1)
        avg, scale = standardize(z[fit])
        X, Q = (z[fit]-avg)/scale, (z[held]-avg)/scale
        beta = b.ridge(X, y)
        main = center+Q @ beta
        require(torch.isfinite(main).all(), 'Non-finite scores')
        scores[mode][arm] = main
        info = diagnostics[mode]
        local = X[:,width:]
        info['local'][arm] = dict(nonconstant=int((local.std(0, unbiased=False)>=CUT).sum()),
                                  rank=rank(local), incremental=rank(X)-info['shared_rank'])
        if arm == 'K0':
            # For each standardized duplicate, sqrt(2)*z gives the same ridge Gram in sample space.
            def compact(x):
                return torch.cat((x[:,:width+3], math.sqrt(2)*x[:,width:][:,j.SIGNED]), dim=1)
            edge.record_max(info, 'compact_score_error', center+compact(Q) @ b.ridge(compact(X),y)-main)
        if arm == 'K1':
            for swap in SWAPS:
                other = features[held,ARMS.index(swap)]
                alt = torch.cat((shared[held], other),dim=1)
                moved = center+((alt-avg)/scale) @ beta
                same = (other == features[held,1]).all(1)
                require(torch.isfinite(moved).all() and torch.equal(moved[same], main[same]),
                        'Fixed probe invariance')
                scores[mode]['fixed.'+swap] = moved

    # Stop before computing any new fitted controls if historical decisions drift.
    for mode in j.WIDTH:
        for k in ('K0','K1'):
            solve(mode, k)
            require(scores[mode][k].argmax(1).tolist() == anchors[mode][k], 'J0/J1 replay drift '+mode+k)
    for mode in j.WIDTH:
        for k in ARMS[2:]:
            solve(mode,k)
    return {m:torch.stack([s[k] for k in DECISIONS],dim=1).argmax(2)
            for m,s in scores.items()}, diagnostics
