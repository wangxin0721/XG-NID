"""U-series CPU diagnostics. No model, optimiser, graph loader or split selection."""
from collections import defaultdict

import numpy as np
import torch
from torch.nn.functional import one_hot

from . import flow_behavior as b
from .packet_content import COLUMNS, require

XCOLS = COLUMNS['clean'][:-5]
PROTOCOL = tuple(range(77, 82))
TARGETS = {'layout': ('DFL', 'DF', 'DF'), 'payload': ('J', 'DFL', 'DFL'),
           'flow': ('J', 'DLP', 'DLP'), 'matched': ('J', 'DFL', 'DFL')}
OOF = ('DF', 'DFL', 'DLP', 'J')
ARMS = ('N', 'M', 'Flow', 'Packet', 'D', 'DF', 'DL', 'DLP', 'DFL', 'J', 'NF', 'Guard', 'Mod')
FOLDS = 5
REPEATS = 32


def bucket(group):
    return int(b.digest('42|U6|'+group)[:16], 16) % FOLDS


def ids(x):
    """Opaque equality classes in first-occurrence order. No hash or feature is exported."""
    lookup = {}
    return [lookup.setdefault(row.tobytes(), len(lookup)) for row in (x+0.).numpy()]


def designs(flow, box, windows, folds):
    """Return B followed by C. A enters only historical checks and coverage counts."""
    require(len(XCOLS) == 33 and XCOLS[-1] == 46 and XCOLS[-17:-1] == tuple(range(30,46))
            and XCOLS+PROTOCOL == COLUMNS['clean'], 'Clean features changed')
    i = torch.cat([torch.where(folds == k)[0] for k in (3,4)])
    n = one_hot(windows[i], 20).double()
    layout, hist, observed = box.tensors(windows)
    l, p = layout[i], hist[i].flatten(1)
    raw = flow[i][:, list(COLUMNS['clean'])].double()
    f = raw.sign()*raw.abs().log1p()
    x, protocol = f[:, :-5], f[:, -5:]
    slots = l[:, :100].reshape(-1,20,5)
    direction, flags = slots[:,:,0], slots[:,:,4]
    y = slots[:,:,1:4].flatten(1)
    filled = flags.sum(1)
    q = filled / (windows[i]+1)
    require(torch.equal(observed[i].any(1), q>0) and (q<=1).all()
            and not p[q==0].any(), 'Presence differs from valid packet lengths')
    cat = lambda *xs: torch.cat(xs, 1)
    m = cat(l[:,100:], q[:,None])
    slot = cat(n, protocol, direction)
    d = cat(slot, flags, m)
    df, dl = cat(d,x), cat(d,y)
    dfl = cat(df,y)
    table = dict(N=n, M=m, Flow=cat(n,f), Packet=cat(n,l,p), D=d, DF=df, DL=dl,
                 DLP=cat(dl,p), DFL=dfl, J=cat(dfl,p), NF=cat(d,x[:,:16],x[:,32:],y,p))
    require(tuple(table)==ARMS[:-2] and table['J'].shape[1]-table['NF'].shape[1]==16,
            'U design disagreement')
    keys = dict(slot=ids(slot), d=ids(d), x=ids(x), y=ids(y), p=ids(p), filled=filled.long().tolist())
    return table, x, q, keys


def readout(fit, target, held, details=None):
    """Fit and standardize only on fit rows. Predictions can include unseen B groups."""
    require(fit.dtype==torch.double and fit.ndim==2 and len(fit)==len(target)>0
            and target.ndim==2 and target.dtype==fit.dtype and fit.shape[1]==held.shape[1],
            'Bad fit or target')
    sd, mean = torch.std_mean(fit, dim=0, unbiased=False)
    scale = torch.where(sd<1e-10, torch.ones_like(sd), sd)
    z = (fit-mean)/scale
    intercept = target.mean(0)
    beta = b.ridge(z, target-intercept)
    result = intercept + ((held-mean)/scale) @ beta
    require(torch.isfinite(result).all(), 'Nonfinite readout')
    if details is not None:
        spec = torch.linalg.svdvals(z)
        details.update(width=fit.shape[1], rank=int((spec > spec[0]*1e-10).sum()), fit=len(fit))
    return result, beta/scale[:,None]


def loss(score, labels):
    return (score-one_hot(labels,8).double()).square().sum(1)


def no_content_fallback(enhanced, base, q):
    result = torch.where(q[:,None]>0, enhanced, base)
    require(torch.equal(result[q==0],base[q==0]), 'Missing content bypass')
    return result


def classify(table, labels_b, q):
    n = len(labels_b)
    target = one_hot(labels_b,8).double()
    scores, specs = {}, {}
    for key, value in table.items():
        specs[key] = {}
        scores[key], _ = readout(value[:n],target,value[n:],specs[key])
    scores['Guard'] = no_content_fallback(scores['J'], scores['DFL'], q[n:])
    return scores, specs


def q_signal(q, slot, n):
    """Center within B-positive support only. A constant or unseen stratum stays inactive."""
    groups = defaultdict(list)
    for i in range(n):
        if q[i] > 0:
            groups[slot[i]].append(i)
    centers = {}
    raw = q.numpy()
    for key, ix in groups.items():
        a = raw[ix]
        if a.max()>a.min():
            centers[key] = float(a.mean())
    have = torch.tensor([v in centers for v in slot]) & (q>0)
    u = torch.tensor([centers.get(v,0.) for v in slot], dtype=torch.double)
    return (q-u)*have, have


def modulate(j, x, q, signal, target, fallback, details=None):
    z = torch.cat((j, signal[:,None]*x), 1)
    n = len(target)
    out, slope = readout(z[:n], target, z[n:], details)
    return no_content_fallback(out,fallback,q[n:]), x[n:] @ slope[-x.size(1):]


def matched_loss(z, label, groups, keys, observed, fold):
    """Mean J loss on all other-group donors within the same held fold and F/L.

    Each donor is evaluated at the receiver label. O(N) sufficient statistics
    include donors with unchanged composition. NaN denotes absence of support.
    """
    y = label.numpy()
    s = z.numpy()
    size = len(y)
    require(len(groups)==len(z)==len(fold)==len(observed)==size, 'Wrong matched population')
    ii = np.flatnonzero(observed)
    value = np.full(size, np.nan)
    changed = np.zeros(size, dtype=bool)
    if len(ii):
        key = np.array([[int(fold[i]),keys['d'][i],keys['x'][i],keys['y'][i]] for i in ii])
        _, unit = np.unique(key, axis=0, return_inverse=True)
        unit = unit.reshape(-1)
        g = np.unique(np.asarray(groups)[ii], return_inverse=True)[1].reshape(-1)
        content = np.asarray(keys['p'])[ii]
        matrix = (s[ii]**2).sum(1)[:,None]+1-2*s[ii]
        def members(*cols):
            ix = np.unique(np.column_stack(cols), axis=0, return_inverse=True)[1].reshape(-1)
            return ix
        own = members(unit,g)
        count = np.bincount(unit)[unit]-np.bincount(own)[own]
        same, both = members(unit,content), members(unit,content,g)
        unchanged = np.bincount(same)[same]-np.bincount(both)[both]
        require(((0<=unchanged) & (unchanged<=count)).all(), 'Donor multiplicity')
        changed[ii] = count>unchanged
        def total(ids):
            sums = np.zeros((int(ids.max())+1,8))
            np.add.at(sums, ids, matrix)
            return sums[ids,y[ii]]
        ok = count>0
        difference = (total(unit)-total(own))/np.maximum(count,1)-matrix[np.arange(len(ii)),y[ii]]
        difference[~changed[ii]] = 0.
        value[ii[ok]] = difference[ok]
    return value, changed


def utilities(scores, labels, rows, observed, fold):
    keys = {k:[r[k] for r in rows] for k in ('d','x','y','p')}
    grouped = [v['group_id'] for v in rows]
    results = {k:(loss(scores[old],labels)-loss(scores[new],labels)).numpy()
               for k,(new,old,_) in TARGETS.items() if k!='matched'}
    results['payload'][~observed] = np.nan
    results['matched'], changed = matched_loss(scores['J'],labels,grouped,keys,observed,fold)
    return results, changed


def crossfit(table, labels, groups):
    n = len(labels)
    require(len(groups)==n and all(groups), 'Need one B group per label')
    fold = torch.tensor([bucket(g) for g in groups])
    target = one_hot(labels,8).double()
    z = {arm:torch.full((n,8), float('nan'),dtype=torch.double) for arm in OOF}
    audit = []
    for k in range(FOLDS):
        fit = torch.where(fold!=k)[0]
        held = torch.where(fold==k)[0]
        a, h = ({groups[i] for i in ix.tolist()} for ix in (fit,held))
        require(bool(a and h) and not (a & h), 'Missing fold or B group leakage')
        for arm in OOF:
            x = table[arm]
            z[arm][held] = readout(x[fit],target[fit],x[held])[0]
        audit.append(dict(fold=k, fit=len(fit), held=len(held), groups=len(h), overlap=0))
    require(all(torch.isfinite(v).all() for v in z.values()), 'Incomplete OOF scores')
    return z, fold.numpy(), audit


def forecast(table, labels, rows, observed):
    """Predict held utility without accepting any C labels or outcomes."""
    n = len(labels)
    require(len(rows)==len(observed)==n, 'B-only forecast')
    groups = [v['group_id'] for v in rows]
    z, folds, audit = crossfit(table,labels,groups)
    values, changed = utilities(z,labels,rows,observed,folds)
    details = dict(folds=audit, assignments=b.digest('|'.join(
        r['sample_id']+':'+str(k) for r,k in zip(rows,folds))), effective_matched=int(changed.sum()),
        targets={})
    estimates = {}
    for name,delta in values.items():
        use = np.isfinite(delta)
        y = delta[use]
        info = dict(n=len(y), groups=len({groups[i] for i in np.flatnonzero(use)}),
                    positives=int((y>1e-12).sum()), negatives=int((y<-1e-12).sum()),
                    mean=float(y.mean()) if len(y) else None,
                    support_by_fold=[int((use & (folds==k)).sum()) for k in range(FOLDS)])
        details['targets'][name] = info
        if info['groups'] < 2:
            estimates[name] = None
            continue
        target = torch.from_numpy(y[:,None])
        pred = [torch.full((len(table['J'])-n,1),float(target.mean()),dtype=torch.double)]
        for features in ('D',TARGETS[name][-1]):
            design = table[features]
            pred.append(readout(design[:n][torch.from_numpy(use)],target,design[n:])[0])
        estimates[name] = torch.cat(pred,1).tolist()
    return estimates, details
