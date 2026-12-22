"""X. CPU closed-form diagnostics on explicit input blocks, upstream of the graph."""
import numpy as np
import torch
from torch.nn.functional import one_hot

from . import evidence_availability as u

LOCK = '2aaebbdf5b9312a0032527c216e8a5df98b7f109'
FAMILIES = ('linear', 'expanded')
WIDTH = 64
EPS = 1e-12
ARMS = ('receiver', 'raw', 'expected', 'label', 'double', 'extra', 'joint')
# name -> (target block, receiver, exact receiver equivalence, sender equivalence)
PATHS = {'payload': ('P', 'DFL', ('d','y','x'), 'p'),
         'flow': ('X', 'DLP', ('d','y','p'), 'x'),
         'layout': ('Y', 'DF', ('d','x'), 'y')}
SOURCES = {'X': ('D', 'DL', 'DLP', 'Packet'), 'P': ('D', 'DL', 'DFL', 'Flow'),
           'Y': ('D', 'DF')}
PARTS = {'X': (('X', 0, 33), ('size', 0, 16), ('flags', 16, 32), ('variation', 32, 33)),
         'P': (('P', 0, 32),), 'Y': (('Y', 0, 60),)}
# Each per-row block contains eligible count, excluded count, denominator and SSE by source.
BLOCKS = [(name, list(src)) for k, src in SOURCES.items() for name,_,_ in PARTS[k]]
require = u.require


def planes(table):
    n = len(table['D'])
    for k,width in dict(N=20,M=3,D=68,DF=101,DL=128,DLP=160,DFL=161,J=193,
                        Flow=58,Packet=154).items():
        a = table[k]
        require(a.dtype==torch.double and a.shape==(n,width) and torch.isfinite(a).all(),
                'X input shape or finite check '+k)
    x, y, p = table['DF'][:,68:], table['DL'][:,68:], table['J'][:,-32:]
    d = table['D']
    slots = table['Packet'][:,20:120].reshape(n,20,5)
    require(torch.equal(table['DFL'],torch.cat((d,x,y),1))
            and torch.equal(table['DLP'],torch.cat((d,y,p),1))
            and torch.equal(table['J'],torch.cat((d,x,y,p),1))
            and torch.equal(d[:,:20],table['N']) and torch.equal(d[:,-3:],table['M'])
            and torch.equal(table['Flow'],torch.cat((d[:,:20],x,d[:,20:25]),1))
            and torch.equal(table['Packet'][:,:20],d[:,:20])
            and torch.equal(slots[:,:,0],d[:,25:45]) and torch.equal(slots[:,:,4],d[:,45:65])
            and torch.equal(slots[:,:,1:4].flatten(1),y)
            and torch.equal(table['Packet'][:,120:122],d[:,65:67])
            and torch.equal(table['Packet'][:,-32:],p),
            'X source blocks drifted')
    windows = table['N'].argmax(1)
    present = table['M'][:,:2].bool()
    observed = {'X': torch.ones_like(x,dtype=torch.bool),
                'Y': (torch.arange(20)[None,:]<=windows[:,None]).repeat_interleave(3,1),
                'P': present.repeat_interleave(16,1)}
    require(torch.equal(table['N'],one_hot(windows,20).double()) and not y[~observed['Y']].any()
            and not p[~observed['P']].any()
            and torch.allclose(p.reshape(n,2,16).sum(2),present.double(),rtol=0,atol=1e-10)
            and torch.equal(slots[:,:,4].bool(),slots[:,:,3]>0)
            and torch.equal(slots[:,:,4].sum(1)/(windows+1),table['M'][:,2])
            and not slots[torch.arange(20)[None,:]>windows[:,None]].any()
            and torch.equal(present.any(1),table['M'][:,2]>0), 'X observation mask drift')
    return {'X':x,'P':p,'Y':y}, observed


def plan(items, labels):
    n = len(labels)
    ids = [r['sample_id'] for r in items]
    group = [r['group_id'] for r in items]
    require(len(ids)==len(set(ids)) and len(ids)>n>0 and not set(group[:n]) & set(group[n:])
            and labels.dtype==torch.long and labels.shape==(n,) and ((labels>=0)&(labels<8)).all(),
            'X IDs, targets or B/C overlap')
    buckets = torch.tensor([u.bucket(g) for g in group[:n]])
    splits, specs = [], []
    for f in range(6):
        a = torch.where(buckets!=f)[0]
        b = torch.where(buckets==f)[0] if f<5 else torch.arange(n,len(items))
        require(len(a)>0 and len(b)>0 and
                not {group[i] for i in a.tolist()} & {group[i] for i in b.tolist()}, 'X fold leakage')
        specs.append(dict(fold=f if f<5 else 'C',fit=len(a),held=len(b),group_overlap=0,
                          fit_counts=torch.bincount(labels[a],minlength=8).tolist()))
        splits.append((a,b))
    require(torch.equal(torch.cat([b for _,b in splits]).sort().values,torch.arange(len(ids))),
            'X incomplete OOF')
    return splits, specs


def features(fit, held, width):
    sd, mu = torch.std_mean(fit,0,unbiased=False)
    scale = torch.where(sd>1e-10,sd,torch.ones_like(sd))
    rng = np.random.Generator(np.random.PCG64(42))
    w = torch.from_numpy(rng.standard_normal((fit.shape[1],width)) / np.sqrt(fit.shape[1]))
    return [torch.tanh(((t-mu)/scale)@w) for t in (fit,held)]


def forecast(fit, target, held, family):
    if family=='expanded':
        f,h = features(fit,held,WIDTH)
        fit, held = torch.cat((fit,f),1), torch.cat((held,h),1)
    return u.readout(fit,target,held)[0]


def cross(table, key, source, observed, splits, family):
    """Only real observations of each target slot/direction enter its nuisance fit."""
    width = {'X':33,'Y':3,'P':16}[key]
    pred = {k:torch.zeros_like(source) for k in SOURCES[key]}
    center, sd = torch.zeros_like(source), torch.zeros_like(source)
    extra = torch.zeros_like(source)
    receiver, = (v[1] for v in PATHS.values() if v[0]==key)
    require(receiver in pred,'Missing receiver reconstruction')
    for a,b in splits:
        for j in range(0, source.shape[1],width):
            col = slice(j,j+width)
            train, held = a[observed[a,j]], b[observed[b,j]]
            if not len(train) or not len(held):
                continue
            target = source[train,col]
            scale, mu = torch.std_mean(target,0,unbiased=False)
            center[held,col], sd[held,col] = mu, scale
            for k in SOURCES[key]:
                r = table[k]
                pred[k][held,col] = forecast(r[train],target,r[held],family)
            # One fixed receiver-only feature per sender coordinate with the same mask.
            r = table[receiver]
            extra[held,col] = features(r[train],r[held],source.shape[1])[1][:,col]
    ok = observed & (sd>1e-10)
    norm = torch.where(ok,sd,torch.ones_like(sd))
    def square(a):
        return torch.where(ok,(a/norm).square(),0.)
    terms = [ok.double(),(observed & ~ok).double(),square(source-center)]
    terms.extend(square(source-pred[k]) for k in SOURCES[key])
    summary = torch.cat([torch.stack([v[:,lo:hi].sum(1) for v in terms],1)
                         for _,lo,hi in PARTS[key]],1)
    require(torch.isfinite(summary).all(), 'Nonfinite overlap')
    return pred[receiver],center,ok,extra,summary


def message(a, target, valid, active):
    """B-only scale and no intercept. Missing inputs and their contribution stay zero."""
    n = len(target)
    fit = active[:n]
    if not fit.any():
        return a.new_zeros((len(a)-n,8))
    a = torch.where(valid,a,0.)
    den = valid[:n].sum(0).clamp_min(1)
    rms = (a[:n].square().sum(0)/den).sqrt()
    z = torch.where(rms>1e-10,a/rms.clamp_min(1e-10),0.)
    return z[n:] @ u.b.ridge(z[:n][fit],target[fit])


def classify(r, s, observed, labels, splits, family, prediction, center, valid, extra):
    n = len(labels)
    target = one_hot(labels,8).double()
    active = observed.any(1)
    q = r.new_zeros((len(s),8))
    for a,b in splits:
        q[b] = forecast(r[a],target[a],r[b],family)
    error = target-q[:n]
    fit = active[:n]
    simple = target-target[fit].mean(0) if fit.any() else target
    out = {'receiver':q[n:]}
    for name, z, t in [('raw',s-center,error),('expected',prediction-center,error),
                       ('label',s-prediction,simple),('double',s-prediction,error),
                       ('extra',extra,error)]:
        out[name] = q[n:]+message(z,t,valid,active)
    joint = torch.cat((r,s),1)
    full = forecast(joint[:n],target,joint[n:],family)
    out['joint'] = torch.where(active[n:,None],full,q[n:])
    scores = torch.stack([out[k] for k in ARMS],1)
    require(torch.isfinite(scores).all() and
            (scores[~active[n:]]==scores[~active[n:],0:1]).all(), 'Nonfinite X scores or bypass')
    return scores


@torch.no_grad()
def infer(table, items, labels_b):
    """No held outcomes or archived model scores in this interface."""
    require(all(set(r)=={'sample_id','group_id'} for r in items), 'Identifiers only for X design')
    splits,specs = plan(items,labels_b)
    raw,observed = planes(table)
    require(len(items)==len(table['D']), 'X feature count')
    panels = {}
    for family in FAMILIES:
        parts, heads = {}, {}
        for name,(key,receiver,_,_) in PATHS.items():
            nuisance = cross(table,key,raw[key],observed[key],splits,family)
            parts[key] = nuisance[-1]
            heads[name] = classify(table[receiver],raw[key],observed[key],labels_b,
                                   splits,family,*nuisance[:-1])
        panels[family] = (torch.cat([parts[k] for k in SOURCES],1).numpy(),
                          torch.stack([heads[k] for k in PATHS],1).numpy())
    return panels,specs
