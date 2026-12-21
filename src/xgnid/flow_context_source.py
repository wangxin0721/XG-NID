"""P0-P6. A supplies unsupervised expectations. Only B labels enter the linear readouts."""
from collections import defaultdict

import torch
from torch.nn.functional import one_hot

from . import flow_structure as s

BASE = s.REDUCED
ADDED = dict(P1=tuple(range(77, 82)), P2=(0, 3), P3=tuple(range(18, 30)),
             P4=tuple(range(47, 75)), P5=(46, 75, 76))
REST = tuple(sorted(i for part in ADDED.values() for i in part))
COLS = {'P0': BASE, **{k: BASE+v for k, v in ADDED.items()}, 'P6': tuple(range(82))}
BLOCK = {'P0': BASE, **ADDED, 'P6': REST}
ARMS = ('Block', 'Flow', 'N3', 'N4', 'N5', 'N6', 'Len', 'Shape')
CHANNELS = ('direction', 'signed_payload', 'abs_payload', 'timing')
ERRORS = ('length_mean', 'own', 'len_donor', 'shape_donor')
TIMES = ('exact', 'off')
TOL = 1e-9
require = s.require


def shape_rotation(ids, groups, codes):
    """C only. No labels or clock keys. Skip an entire block when no rotation is legal."""
    keys = torch.tensor([k+2 if k is not None else 0 for k in codes], dtype=torch.long)
    idx = s.b.donors(ids, groups, keys, torch.full_like(keys, 4))
    ok = idx >= 0
    require(torch.equal(idx[ok].sort().values, torch.where(ok)[0])
            and torch.equal(keys[ok], keys[idx[ok]])
            and not (set(keys[ok].tolist()) & set(keys[~ok].tolist()))
            and all(groups[i] != groups[j] for i, j in enumerate(idx.tolist()) if j >= 0),
            'Invalid structural rotation')
    return idx


def field_checks(flow):
    """Report, never remap, drop, or select columns on the basis of these checks."""
    require(flow.ndim == 2 and flow.shape[1] == 82 and torch.isfinite(flow).all(), 'Flow82')
    def binary(indices):
        x = flow[:, list(indices)]
        good = ((x == 0) | (x == 1)).all(1)
        zero, one = good & (x.sum(1) == 0), good & (x.sum(1) == 1)
        return dict(one_hot=int(one.sum()), zero=int(zero.sum()), invalid=int((~(zero | one)).sum()))
    roll = flow[:, [i for i in ADDED['P4'] if i not in (66, 67)]]
    std = flow[:, [10, 13, 14, 17]].double().std(dim=1, unbiased=True)
    agree = torch.isclose(flow[:, 46].double(), std, rtol=1e-5, atol=1e-5)
    durations = flow[:, [0, 3]]
    intervals = flow[:, 18:30].reshape(-1, 3, 4)
    return dict(rows=len(flow), protocol=binary(ADDED['P1']), expiration=binary((75, 76)),
                size_std_agree=int(agree.sum()), duration_negative=int((durations < 0).any(1).sum()),
                duration_range=[float(durations.min()), float(durations.max())],
                interval_range=[float(intervals.min()), float(intervals.max())],
                interval_negative=int((intervals < 0).flatten(1).any(1).sum()),
                interval_min_over_max=int((intervals[:, :, 0] > intervals[:, :, 3]).any(1).sum()),
                rolling_counts_negative_or_fractional=int(((roll < 0) | (roll != roll.floor())).any(1).sum()),
                rolling_duration_negative=int((flow[:, [66, 67]] < 0).any(1).sum()),
                rolling_request_over_350=int((flow[:, [47, 48, 49, 50, 62, 63]] > 350).any(1).sum()))


def fixed_readout(public, extras, fit, y):
    """Use the exact N5 feature statistics and coefficients for all three C evaluations."""
    x = torch.cat((public, extras[0]), 1)
    std, avg = torch.std_mean(x[fit], dim=0, unbiased=False)
    scale = torch.where(std < 1e-10, torch.ones_like(std), std)
    center = y.mean(0)
    beta = s.b.ridge((x[fit]-avg)/scale, y-center)
    return [center + ((torch.cat((public[~fit], e[~fit]), 1)-avg)/scale) @ beta for e in extras]


def channel_mse(p, predicted, width):
    x = (p-predicted).square().reshape(len(p), -1, width).mean(1)
    return torch.cat((x[:, :4].mean(1, keepdim=True), x[:, 4:]), 1)


def length_block(values, flow, ref, donor, shape, width):
    means, base = s.predict_behavior(flow, values, ref)
    p, u = values[~ref], means[~ref]
    add, aligned, wrong = s.decompose(values[ref], means[ref], p, u, donor)
    # Substitute the donor only in the centered interaction. The additive path stays local.
    right = s.mean_distance(values[ref], u)
    def replace(d):
        return (p-u[d]).abs() + (right-right[d])
    require(torch.allclose(replace(donor), wrong, rtol=0, atol=TOL), 'Wrong length intervention')
    # Identity placeholders are never scored or published for rows lacking a legal donor.
    ds = torch.where(shape >= 0, shape, torch.arange(len(shape)))
    errors = torch.stack([channel_mse(p, z, width) for z in (base, u, u[donor], u[ds])], 1)
    moved = torch.stack([(u-u[d]).abs().amax(1) > TOL for d in (donor, ds)], 1)
    return (p, u, add, aligned, wrong, replace(ds)), errors, moved


def blocks(raw, n, meta, folds, donor, shape, single, timing):
    """A per-length reference and common B/C feature blocks. No row selection by label."""
    x = raw.double()
    f = x.sign()*x.abs().log1p()
    fields = s.packet_fields(meta, timing)
    width = fields.shape[1]
    support = n == 1 if single else n >= 2
    idx = torch.where(support & (folds >= 3))[0]
    pos = torch.full_like(n, -1)
    pos[idx] = torch.arange(len(idx))
    offset = n.cumsum(0)-n
    data = torch.zeros(6, len(idx), (1 if single else 19)*width, dtype=torch.double)
    errors = torch.empty(len(idx), 4, width-3, dtype=torch.double)
    moved = torch.empty(len(idx), 2, dtype=torch.bool)
    for length in sorted(set(n[support].tolist())):
        rows = torch.where(n == length)[0]
        ref = folds[rows] < 3
        recv = rows[~ref]
        require(ref.any() and (folds[recv] == 3).any() and (folds[recv] == 4).any(),
                'Missing A, B or C support')
        def local(mapping, optional):
            v = mapping[recv]
            used = v >= 0
            loc = torch.searchsorted(recv, v[used])
            require((optional or used.all()) and torch.equal(recv[loc], v[used])
                    and torch.equal(folds[recv[used]], folds[v[used]]) and (recv[used] != v[used]).all(),
                    'Wrong receiver, length or split')
            out = torch.full_like(v, -1)
            out[used] = loc
            return out
        vals = fields[offset[rows, None]+torch.arange(length)].flatten(1)
        parts, err, change = length_block(vals, f[rows], ref, local(donor, False), local(shape, True), width)
        for target, src in zip(data, parts):
            target[pos[recv], :length*width] = src
        errors[pos[recv]], moved[pos[recv]] = err, change
    require(torch.isfinite(data).all() and torch.isfinite(errors).all(), 'Prediction or MSE not finite')
    return idx, f[idx], data, errors, moved


def probe(flow, n, meta, folds, donor, shape, single, timing, group, labels_b):
    """One ablation. New columns enter directly and through the A-fitted estimate."""
    cols = COLS[group]
    raw = flow[:, list(cols)]
    idx, f, data, errors, moved = blocks(raw, n, meta, folds, donor, shape, single, timing)
    fit = folds[idx] == 3
    require(labels_b.shape == (int(fit.sum()),) and labels_b.dtype == torch.long, 'B labels only')
    target = one_hot(labels_b, 8).double()
    p, u, add, aligned, wrong, swap = data
    size = one_hot(n[idx], 20).double()
    extra = f[:, [cols.index(k) for k in BLOCK[group]]]
    public = torch.cat((size, f, u, p), 1)
    designs, scores = {}, []
    for name, cols_in in zip(ARMS[:6], ((size, extra), (size, f), (size, f, u),
                                       (public, add), (public, aligned), (public, wrong))):
        score, designs[name] = s.readout(torch.cat(cols_in, 1), fit, target)
        scores.append(score)
    own, dl, ds = fixed_readout(public, (aligned, wrong, swap), fit, target)
    require(torch.allclose(own, scores[4], atol=TOL, rtol=0)
            and torch.equal(own.argmax(1), scores[4].argmax(1))
            and len({designs[k]['width'] for k in ('N4', 'N5', 'N6')}) == 1, 'Fixed path or budget drift')
    result = torch.stack([*scores, dl, ds], 1)
    require(torch.isfinite(result).all(), 'Nonfinite diagnostic')
    held = idx[~fit]
    return held, result, designs, raw[held], u[~fit], errors[~fit], moved[~fit]


def collisions(rows, raw, mu, margin):
    """Count ties jointly before any aggregation. Bit order raw, expectation, score."""
    groups = defaultdict(lambda: [[], []])
    for i, row in enumerate(rows):
        if row['label'] in (1, 3):
            groups[row['scope']['key'][0]][int(row['label'] == 3)].append(i)
    totals = {}
    for k, (w, r) in groups.items():
        if not w or not r:
            continue
        counts = torch.zeros(8, dtype=torch.long)
        right = torch.tensor(r)
        for batch in range(0, len(w), 64):
            left = torch.tensor(w[batch:batch+64])[:, None]
            same = (raw[left] == raw[right]).all(-1)
            close = (mu[left]-mu[right]).abs().amax(-1) <= TOL
            tied = (margin[left]-margin[right]).abs() <= s.TIE
            counts += torch.bincount((4*same.long()+2*close.long()+tied.long()).flatten(), minlength=8)
        totals[str(k)] = dict(n=rows[w[0]]['windows'], web=len(w), recon=len(r), cells=counts.tolist())
    return totals
