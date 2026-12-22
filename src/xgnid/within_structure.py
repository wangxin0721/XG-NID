"""Float64, train-internal V diagnostics. No data loaders, training loop or optimiser."""
from collections import defaultdict
import hashlib

import numpy as np
import torch
from torch.nn.functional import one_hot

from . import evidence_availability as u

require = u.require
WIDTH = 64
HEADS = ('A', 'B', 'C', 'D', 'E', 'LxP', 'E0')
DIRECT = ('D', 'E', 'LxP')
EPS = 1e-12
LOCK = 'a4748de8046346c6fe4b5ffc052e12bc23dc93ff'


def structure(r):
    return r['d'], r['x'], r['y']


def shard(r):
    key = '42|V5|%d|%d|%d' % structure(r)
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) % 5


def groups(rows, keep, fold=None):
    pools = defaultdict(list)
    for i in np.flatnonzero(keep):
        key = structure(rows[i])
        if fold is not None:
            key = (int(fold[i]),) + key
        pools[key].append(int(i))
    return pools


def normalized(x, fit):
    sd, center = torch.std_mean(x[fit], dim=0, unbiased=False)
    return (x-center)/torch.where(sd < 1e-10, torch.ones_like(sd), sd)


def designs(table, fit):
    """All fitted preprocessing uses only B. Opaque group ids never enter a feature."""
    d, l, s = table['D'], table['DL'], table['DFL']
    p, x = table['J'][:, -32:], table['DF'][:, d.shape[1]:]
    require(x.shape[1] == 33 and l.shape[1] == 128 and s.shape[1] == 161, 'V feature binding')
    residual = x-u.readout(l[fit], x[fit], l)[0]
    rng = np.random.default_rng(42)

    def project(t):
        matrix = torch.from_numpy(rng.standard_normal((t.shape[1], WIDTH)) / np.sqrt(t.shape[1]))
        return torch.tanh(normalized(t, fit) @ matrix)

    p1, p2, xr, ll = map(project, (p, p, residual, l))
    common = torch.cat((s, p), 1)
    features = dict(A=d, B=s, C=torch.cat((l, p, p1*p2), 1),
                    D=torch.cat((common, p1*p2), 1), E=torch.cat((common, p1*xr), 1),
                    LxP=torch.cat((common, p1*ll), 1))
    features['E0'] = features['E']
    require({features[k].shape[1] for k in DIRECT} == {193+WIDTH}, 'Matched width')
    return features, (p1, xr, ll)


def centering(rows, fold):
    """Equal total mass per S/fold. Within-group contrasts use no C inputs."""
    idx = torch.empty(len(rows), dtype=torch.long)
    pools = groups(rows, np.ones(len(rows), bool), fold)
    for number, ix in enumerate(pools.values()):
        idx[ix] = number
    count = torch.bincount(idx).double()
    weights = (1./(count[idx]*len(pools)))[:, None]

    def within(t):
        sums = t.new_zeros((len(count), t.shape[1]))
        sums.index_add_(0, idx, t)
        return t - (sums/count[:, None])[idx]
    return weights, within, len(pools)


def fit_readout(design, fit, target, held, centered=None, contrast=True):
    """Normal equations for group-mean MSE plus the within-structure MSE."""
    v = normalized(design, fit)
    x, test = v[fit], v[held]
    if centered is None:
        w = x.new_full((len(fit), 1), 1./len(fit))
        contrast = False
    else:
        w, within, _ = centered
    mu, base = (x*w).sum(0), (target*w).sum(0)
    x = x-mu
    rhs = x.T @ ((target-base)*w)
    gram = x.T @ (x*w)
    if contrast:
        dx = within(x)
        rhs += dx.T @ (within(target)*w)
        gram += dx.T @ (dx*w)
    sv = torch.linalg.svdvals(x)
    rank = int((sv > 1e-10*sv[0]).sum())
    gram.diagonal().add_(u.b.RIDGE)
    beta = torch.linalg.solve(gram, rhs)
    pred = base+(test-mu) @ beta
    require(torch.isfinite(pred).all(), 'Nonfinite V projection')
    sd = torch.std(design[fit], dim=0, unbiased=False)
    slope = beta/torch.where(sd < 1e-10, torch.ones_like(sd), sd)[:, None]
    return pred, slope, dict(fit=len(fit), width=x.shape[1], rank=rank, within=contrast)


def mixed(designs_by_arm, projections, held, arm, slope):
    """Four corners at fixed layout. Change only X, only P, then both."""
    ix = held[:min(len(held), 2048)]
    j = ix.roll(1)
    p, xr, _ = projections
    orig, other = designs_by_arm[arm][ix], designs_by_arm[arm][j]
    # Layout held fixed. For LxP this means keeping its layout factor fixed too.
    xe = slice(68, 101)
    alt_x, alt_p, both = orig.clone(), orig.clone(), orig.clone()
    alt_x[:, xe] = both[:, xe] = other[:, xe]
    alt_p[:, 161:193] = both[:, 161:193] = other[:, 161:193]
    if arm == 'E':
        alt_x[:, -WIDTH:] = xr[j]*p[ix]
        alt_p[:, -WIDTH:] = xr[ix]*p[j]
        both[:, -WIDTH:] = other[:, -WIDTH:]
    elif arm == 'D':
        alt_p[:, -WIDTH:] = both[:, -WIDTH:] = other[:, -WIDTH:]
    elif arm == 'LxP':
        alt_p[:, -WIDTH:] = both[:, -WIDTH:] = projections[2][ix]*p[j]
    # Mixed differences cancel the intercept; subtract features before projecting.
    diff = (orig-alt_x)-(alt_p-both)
    gap = float((diff @ slope).abs().max())
    if arm != 'E':
        require(gap < 1e-9, 'Nonadditive control')
    return gap


def estimates(table, rows, labels_b, reference=None):
    """B labels only. Last rows are C, solely used as prediction inputs."""
    nb = len(labels_b)
    require(0 < nb < len(rows) and all(len(a) == len(rows) for a in table.values()), 'V shapes')
    b, c = rows[:nb], rows[nb:]
    gids = [r['group_id'] for r in b]
    require(not set(gids).intersection(r['group_id'] for r in c), 'B/C group overlap')
    observed = np.array([r['filled'] > 0 for r in b])
    held = torch.arange(nb, len(rows))
    z, k, folds = u.crossfit(table, labels_b, gids)
    vals, active = u.utilities(z, labels_b, b, observed, k)
    ok = np.isfinite(vals['matched']) & active
    ids = np.flatnonzero(ok)
    stats = dict(b=nb, c=len(c), folds=folds, observed=int(observed.sum()),
                 matched=int(np.isfinite(vals['matched']).sum()), effective=len(ids),
                 fold_support=[int((ok & (k == j)).sum()) for j in range(5)])
    if reference is not None:
        require(stats['matched'] == reference['targets']['matched']['n'] and
                stats['effective'] == reference['effective_matched'] and folds == reference['folds']
                and stats['fold_support'] and
                u.b.digest('|'.join(r['sample_id']+':'+str(f) for r, f in zip(b, k))) ==
                reference['assignments'], 'B OOF binding')
        for name, a in vals.items():
            rec = reference['targets'][name]
            require(abs(float(np.nanmean(a))-rec['mean']) < 1e-9 and
                    int((a > EPS).sum()) == rec['positives'] and
                    int((a < -EPS).sum()) == rec['negatives'], 'B U6 target drift')
    target = one_hot(labels_b, 8).double()
    output = [dict() for _ in c]
    for key in ('J','DFL'):
        t = table[key]
        scores = u.readout(t[:nb], target, t[held])[0]
        for rec, v in zip(output, scores.tolist()):
            rec[key] = v
    # Unsupported small refits must never manufacture a zero utility estimate.
    if len(ids) < 2 or len(set(gids[i] for i in ids)) < 2:
        return output, dict(stats, supported=False)
    fit = torch.from_numpy(ids)
    cen = centering([b[i] for i in ids], k[ids])
    if cen[2] < 2:
        return output, dict(stats, supported=False)
    responses = torch.from_numpy(np.stack([vals['payload'][ids], vals['matched'][ids]], axis=1))
    stats.update(supported=True, units=cen[2], forecasts={}, direct={})
    for item in output:
        item.update(forecasts={}, direct={})
    for direct in (False, True):
        if direct:
            fit = torch.from_numpy(np.flatnonzero(observed))
        features, projections = designs(table, fit)
        specs = stats['direct' if direct else 'forecasts']
        for name in (DIRECT if direct else HEADS):
            pred, slope, spec = fit_readout(features[name], fit, target[fit] if direct else responses,
                                            held, None if direct else cen, name != 'E0')
            if name in DIRECT:
                spec['mixed_max'] = mixed(features, projections, held, name, slope)
            specs[name] = spec
            for rec, value in zip(output, pred.tolist()):
                rec['direct' if direct else 'forecasts'][name] = value
        del features, projections
    return output, stats


def infer(table, rows, labels_b, reference):
    nb = len(labels_b)
    main, overall = estimates(table, rows, labels_b, reference)
    require(overall['supported'], 'Missing locked B utility support')
    split = np.array([shard(r) for r in rows])
    isolated = [None]*(len(rows)-nb)
    meta = []
    known = set(map(structure, rows[:nb]))
    for j in range(5):
        b = np.flatnonzero(split[:nb] != j)
        c = np.flatnonzero(split[nb:] == j)
        if not len(c):
            meta.append(dict(shard=j, c=0, overlap=0))
            continue
        ix = np.concatenate((b, c+nb))
        sub = [rows[i] for i in ix]
        overlap = set(map(structure, sub[:len(b)])) & set(map(structure, sub[len(b):]))
        require(not overlap, 'Structure leakage')
        print('V5 excluding structure shard', j, 'B', len(b), 'C', len(c), flush=True)
        labs = labels_b[torch.from_numpy(b)]
        if len({u.bucket(r['group_id']) for r in sub[:len(b)]}) < 5:
            pred, details = [None]*len(c), dict(b=len(b), c=len(c), supported=False)
        else:
            t = {k: v[torch.from_numpy(ix)] for k,v in table.items() if k in ('D','DF','DL','DFL','DLP','J')}
            pred, details = estimates(t, sub, labs)
            del t
        for i, z in zip(c, pred):
            isolated[i] = z if details['supported'] else None
        meta.append(dict(details, shard=j, overlap=0))
    return [dict(main=x, isolated=z, known=structure(r) in known, shard=shard(r))
            for x,z,r in zip(main,isolated,rows[nb:])], dict(primary=overall, isolation=meta)
