"""Training-internal closed forms. Does not load graphs or accept evaluation labels."""
from collections import defaultdict
import math

import numpy as np
import torch

from . import within_structure as v

require = v.require
LOCK = 'cfae43c5abffb40797b1818d8890adad0fb31536'
WR, BS = (1, 3), (0, 2)
ARMS = ('P', 'D', 'LxP', 'E')
MODES = ('base', 'single', 'pair', 'flip')
AUX = .25
C = 1 / math.sqrt(2)
EPS = v.EPS
SCOPES = ('all', 'strict', 'template', 'no_9_19')


def masks(rows, inner=False):
    obs = np.array([bool(r['filled']) for r in rows])
    if inner:
        return {'all': obs}
    strict = obs & np.array([not (any(r['seen']) or r['shared_hist'] or r['shared_prefix'])
                             for r in rows])
    return dict(all=obs, strict=strict,
                template=strict & np.array([not r['template_seen'] for r in rows]),
                no_9_19=obs & np.array([r['windows'] not in (9, 19) for r in rows]))


def pairs(rows, labels, allowed, classes=WR):
    """One orientation per unordered pair. Keep each structure's own support."""
    group = np.array([r['group_id'] for r in rows])
    p = np.array([r['p'] for r in rows])
    pools = v.groups(rows, allowed & np.isin(labels, classes))
    result = {}
    for key, members in pools.items():
        ix = np.array(members)
        a, b = (ix[labels[ix] == t] for t in classes)
        if not len(a) or not len(b):
            continue
        i, j = np.nonzero((group[a, None] != group[b]) & (p[a, None] != p[b]))
        if len(i):
            result[key] = a[i], b[j]
    return result


def contexts(rows, allowed):
    """Label-blind. Exclude EVERY receiver group in S, including masked members."""
    gids = defaultdict(set)
    layouts = defaultdict(list)
    for i, r in enumerate(rows):
        gids[v.structure(r)].add(r['group_id'])
        if allowed[i]:
            layouts[r['d'], r['y']].append(i)
    out = {}
    for key, ix in v.groups(rows, allowed).items():
        d, x, y = key
        alt = [j for j in layouts[d, y] if rows[j]['x'] != x
               and rows[j]['group_id'] not in gids[key]]
        if alt:
            out[key] = ix, alt
    return out


def normal_terms(x, support):
    """x includes the intercept. No expansion to a dense pairs-by-features table."""
    unary = x.new_zeros((x.shape[1], x.shape[1]))
    gram = torch.zeros_like(unary)
    rhs = x.new_zeros(x.shape[1])
    counts = x.new_zeros(len(x))
    for i, j in support.values():
        mass = 1. / (len(support) * len(i))
        for ids in (i, j):
            counts += torch.from_numpy(np.bincount(ids, minlength=len(x))).double() * (.5 * mass)
        for k in range(0, len(i), 1024):
            diff = (x[i[k:k+1024]] - x[j[k:k+1024]]) * .5
            gram.addmm_(diff.T, diff, alpha=mass)
            # single and pair have the same linear term.
            rhs += (C * mass) * diff.sum(0)
    unary.addmm_(x.T, x * counts[:, None])
    return {'single': (unary, rhs), 'pair': (gram, rhs), 'flip': (gram, torch.zeros_like(rhs))}


def readouts(feat, target, support):
    """Rotate the W/R contrast back into eight scores without moving the other axes."""
    n = len(target)
    sd, mu = torch.std_mean(feat[:n], dim=0, unbiased=False)
    scale = torch.where(sd < 1e-10, torch.ones_like(sd), sd)
    full = torch.cat(((feat-mu)/scale, feat.new_ones((len(feat), 1))), 1)
    x, hold = full[:n], full[n:]
    gram = x.T @ x / n
    gram.diagonal()[:-1].add_(v.u.b.RIDGE)
    rhs = x.T @ target / n
    base = torch.linalg.solve(gram, rhs)
    axis = x.new_zeros(8)
    axis[1], axis[3] = C, -C
    coeff = {'base': base}
    for mode, (extra, linear) in normal_terms(x, support).items():
        beta = torch.linalg.solve(gram + AUX*extra, rhs @ axis + AUX*linear)
        coeff[mode] = base + (beta - base @ axis)[:, None]*axis
    pred = {k: hold @ b for k, b in coeff.items()}
    slope = {k: b[:-1] / scale[:, None] for k, b in coeff.items()}
    sv = torch.linalg.svdvals(x[:, :-1])
    return pred, slope, dict(width=len(scale), rank=int((sv > 1e-10*sv[0]).sum()), fit=n)


def replacements(rows, context, p, xr, slopes, out):
    """Expected W-R margin shift under a different X, keeping main effects intact."""
    beta = torch.stack([slopes[m][-v.WIDTH:, 1]-slopes[m][-v.WIDTH:, 3] for m in MODES], 1)
    for scope, mapping in context.items():
        for key, (ix, donor) in mapping.items():
            require(all(v.structure(rows[i]) == key for i in ix), 'Different receiver S')
            alt = xr[donor].mean(0)
            changes = (p[ix] * (alt - xr[ix])) @ beta
            for i, change in zip(ix, changes.tolist()):
                out[i]['foreign'][scope] = dict(n=len(donor), shift=change)


def project(table, train, held, labels, inner=False):
    """Only train has labels. All evaluation masks and donors stay in one partition."""
    n = len(train)
    require(len(labels) == n and len(held) and len(table['DL']) == n + len(held),
            'W fold shapes')
    require(not {r['group_id'] for r in train}.intersection(r['group_id'] for r in held),
            'W group leak')
    active = np.array([bool(r['filled']) for r in train])
    ids = torch.from_numpy(np.flatnonzero(active))
    require(len(ids) >= 2, 'W missing B content')
    support = pairs([train[i] for i in ids.tolist()], labels[ids].numpy(), np.ones(len(ids), bool))
    target = torch.nn.functional.one_hot(labels, 8).double()
    fallback = v.u.readout(table['DFL'][:n], target, table['DFL'][n:])[0]
    keep = torch.cat((ids, torch.arange(n, n+len(held))))
    t = {k: table[k][keep] for k in ('D', 'DL', 'DF', 'DFL', 'J')}
    features, proj = v.designs(t, torch.arange(len(ids)))
    features['P'] = features['D'][:, 161:]
    test = torch.arange(len(ids), len(keep))
    context = {key: contexts(held, mask) for key, mask in masks(held, inner).items()}
    output = [dict(base={}, delta={}, foreign={}) for _ in held]
    detail = dict(observed=len(ids), groups=len(support), pairs=sum(len(i) for i, _ in support.values()),
                  supported=len(support) >= 2, arms={})
    missing = torch.tensor([not r['filled'] for r in held], dtype=torch.bool)
    for arm in ARMS:
        pred, slopes, spec = readouts(features[arm], target[ids], support)
        if arm in v.DIRECT:
            spec['mixed'] = v.mixed(features, proj, test, arm, slopes['base'])
        if arm == 'E':
            p, xr = (a[test] for a in proj[:2])
            for ix in v.groups(held, ~missing.numpy()).values():
                if len(ix) > 1:
                    require(float((xr[ix] - xr[ix[0]]).abs().max()) < 1e-9, 'Same S changed X factor')
            replacements(held, context, p, xr, slopes, output)
        detail['arms'][arm] = spec
        for z in pred.values():
            z[missing] = fallback[missing]
            require(torch.isfinite(z).all(), 'Nonfinite W score')
        base = pred['base']
        # W changes by delta and R by -delta. No other class changes.
        delta = torch.stack([pred[key][:, 1]-base[:, 1] for key in MODES[1:]], 1)
        for row, scores, changes in zip(output, base.tolist(), delta.tolist()):
            row['base'][arm] = scores
            row['delta'][arm] = changes
    return output, detail


def infer(table, items, labels_b, flags):
    """B->C, leave-S-shard-out B->C and strictly cross-fitted B->B."""
    nb = len(labels_b)
    b = items[:nb]
    # Whitelist only masks, never C labels or scores.
    keys = ('seen', 'shared_hist', 'shared_prefix', 'template_seen', 'windows')
    require(len(items) == nb + len(flags) and all(r['sample_id'] == a['sample_id']
            for r, a in zip(items[nb:], flags)), 'C order drift')
    c = [dict(r, **{k:a[k] for k in keys}) for r, a in zip(items[nb:], flags)]
    result = {name: [None]*size for name, size in
              [('main', len(c)), ('isolated', len(c)), ('inner', nb)]}
    specs = []
    split = np.array([v.shard(r) for r in items])
    for name, target in [('main', c), ('isolated', c), ('inner', b)]:
        inner = name == 'inner'
        offset = 0 if inner else nb
        for shard in ([None] if name == 'main' else range(5)):
            held = np.arange(len(target))
            fit = np.arange(nb)
            if shard is not None:
                held = held[split[offset:offset+len(target)] == shard]
                if not len(held):
                    continue
                fit = fit[split[:nb] != shard]
                if inner:
                    exclude = {b[i]['group_id'] for i in held}
                    fit = np.array([i for i in fit if b[i]['group_id'] not in exclude], dtype=np.int64)
            train, ev = [b[i] for i in fit], [target[i] for i in held]
            common = set(map(v.structure, train)) & set(map(v.structure, ev))
            require(shard is None or not common, 'S overlap')
            take = torch.from_numpy(np.r_[fit, held+offset])
            sub = {k: table[k][take] for k in ('D', 'DL', 'DF', 'DFL', 'J')}
            pred, detail = project(sub, train, ev, labels_b[torch.from_numpy(fit)], inner)
            for i, q in zip(held, pred):
                require(result[name][i] is None, 'Duplicate W fold')
                result[name][i] = q
            specs.append(dict(name=name, shard=shard, fit=len(fit), held=len(held),
                              group_overlap=0, shared_structures=len(common), **detail))
            print('W closed forms', name, shard, 'fit', len(fit), 'held', len(held),
                  'WR structures', detail['groups'], flush=True)
    require(all(all(seq) for seq in result.values()), 'W uncovered rows')
    return result, specs
