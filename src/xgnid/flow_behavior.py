"""Closed-form order reference and group-separated, train-only behavior probes."""
from collections import defaultdict
import hashlib
import math

import torch

CHANNELS = ('switch', 'payload', 'timing')
PROBES = ('flow', 'common', 'amplitude', 'length', 'mismatch', 'aligned')
RIDGE = .001


def require(flag, reason):
    if not flag:
        raise ValueError(reason)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fold(group):
    return int(digest('42|behavior-v1|'+group)[:16],16) % 5


def masks(lengths, complete):
    return complete[:,None] & (lengths[:,None] >= lengths.new_tensor([2,2,3]))


def expectation(values, fixed_first):
    """Mean absolute successive difference versus a uniform permutation of positions."""
    tail = values[:,1:] if fixed_first else values
    n = tail.shape[1]
    require(n >= 2 and values.ndim == 2, 'Too few positions')
    ordered = values.diff(dim=1).abs().mean(1)
    # Sum over the strict upper triangle in sorted order, including duplicate positions.
    factors = 2*torch.arange(n,device=values.device,dtype=values.dtype)-(n-1)
    null = 2*(tail.sort(dim=1).values*factors).sum(1)/(n*(n-1))
    if fixed_first:
        first = (values[:,:1]-tail).abs().mean(1)
        null = (first+(n-1)*null)/n
    return ordered, null.clamp_min(0)


def behavior(meta, lengths, complete):
    """Rows [four direction indicators, log gap, signed log-size change, continuity]."""
    require(meta.shape == (int(lengths.sum()),7) and torch.isfinite(meta).all()
            and lengths.ndim==1 and lengths.shape==complete.shape and complete.dtype==torch.bool
            and (lengths>=0).all() and (lengths<=19).all(), 'Window shape')
    require(((meta[:,:4]==0)|(meta[:,:4]==1)).all() and (meta[:,:4].sum(1)==1).all()
            and (meta[:,4]>=0).all() and ((meta[:,6]==0)|(meta[:,6]==1)).all(), 'Metadata domain')
    offset = lengths.cumsum(0)-lengths
    actual = torch.zeros(len(lengths),3,dtype=torch.float64)
    null = torch.zeros_like(actual)
    valid = masks(lengths,complete)
    for n in range(2,20):
        idx = torch.where((lengths==n)&complete)[0]
        if not len(idx):
            continue
        block = meta[offset[idx,None]+torch.arange(n)].double()
        codes = block[:,:,:4].argmax(2)
        require((block[:,:-1,6]==1).all() and (block[:,-1,6]==0).all() and
                torch.equal(codes[:,:-1]%2,codes[:,1:]//2), 'Broken or crossing chain')
        direction = torch.cat((codes[:,:1]//2,codes%2),1).double()
        log_size = torch.cat((torch.zeros_like(block[:,:1,5]),block[:,:,5].cumsum(1)),1)
        for k, values in enumerate((direction,log_size,block[:,:,4])):
            if k==2 and n<3:
                continue
            actual[idx,k], null[idx,k] = expectation(values, k!=2)
    return actual, null, valid


def donors(ids, groups, lengths, folds):
    """No labels. Within each B/C length stratum rotate contiguous group blocks."""
    bins = defaultdict(list)
    for i, (n,f) in enumerate(zip(lengths.tolist(),folds.tolist())):
        if f>=3 and n>=2:
            bins[f,n].append(i)
    result = torch.full_like(lengths,-1)
    for indices in bins.values():
        blocks = defaultdict(list)
        for i in indices:
            blocks[groups[i]].append(i)
        shift = max(map(len,blocks.values()))
        if 2*shift>len(indices):
            continue
        order = [i for g in sorted(blocks,key=digest)
                 for i in sorted(blocks[g],key=lambda j:digest(ids[j]))]
        moved = order[shift:]+order[:shift]
        require(all(groups[i]!=groups[j] for i,j in zip(order,moved)), 'Same-group donor')
        result[order] = torch.tensor(moved)
    return result


def scale(x, fit):
    std, mu = torch.std_mean(x[fit], dim=0, unbiased=False)
    return (x-mu)/torch.where(std<1e-10,torch.ones_like(std),std)


def ridge(x, y):
    """Minimize mean squared error plus fixed L2 on the coefficients."""
    require(len(x)>0 and len(x)==len(y), 'Empty fit')
    gram = x.T @ x
    gram.diagonal().add_(RIDGE*len(x))
    return torch.linalg.solve(gram, x.T @ y)


def length_means(x,n,fit):
    total = x.new_zeros((20,x.shape[1]))
    total.index_add_(0,n[fit],x[fit])
    counts = torch.bincount(n[fit],minlength=20)
    table = total/counts.clamp_min(1)[:,None]
    table[counts==0] = x[fit].mean(0)
    return table[n], counts[n]==0


def single_column(flow, target, fit):
    """A-only univariate check. The selected column never changes a predictor."""
    x = scale(flow,fit)
    center = target[fit].mean()
    slope = (x[fit].T @ (target[fit]-center))/int(fit.sum())
    k = int(slope.abs().argmax())
    return k, center+x[:,k]*slope[k]


def fit_behavior(flow, n, target, valid, folds):
    require(flow.shape==(len(n),82) and torch.isfinite(flow).all(), 'Flow82')
    flow = flow.double()
    logged = flow.sign()*flow.abs().log1p()
    w = torch.randn(82,128,dtype=flow.dtype,generator=torch.Generator().manual_seed(42))/math.sqrt(82)
    mu, length, one = [torch.zeros_like(target) for _ in range(3)]
    missing = torch.zeros_like(valid)
    columns = []
    for k in range(3):
        fit = valid[:,k] & (folds<3)
        require(bool(fit.any()),'Missing behavior fit')
        y = target[:,k:k+1]
        z = scale(logged,fit).clamp(-6,6)
        design = torch.cat((z,torch.tanh(z@w)),1)
        center, unseen = length_means(design,n,fit)
        length_y, _ = length_means(y,n,fit)
        design -= center
        beta = ridge(design[fit],(y-length_y)[fit])
        predicted = length_y+design@beta
        predicted[unseen] = length_y[unseen]
        kcol, check = single_column(flow,y[:,0],fit)
        columns.append(kcol)
        for out,v in ((mu,predicted[:,0]),(length,length_y[:,0]),(one,check)):
            out[:,k] = torch.where(valid[:,k],v,0.)
        missing[:,k] = unseen & valid[:,k]
        del design, center
    require(all(torch.isfinite(x).all() for x in (mu,length,one)), 'Nonfinite behavior prediction')
    return mu, length, one, missing, columns


def classify(logged, n, valid, null, target, mu, length, wrong, fit, eval_mask, fit_labels):
    """One closed-form diagnostic per design. Never accepts evaluation labels."""
    require(len(fit_labels)==int(fit.sum()) and not (fit&eval_mask).any()
            and eval_mask.any() and len(torch.unique(fit_labels))==8, 'Invalid probe split')
    y = torch.nn.functional.one_hot(fit_labels,8).double()
    center = y.mean(0)
    base = torch.cat((logged,torch.nn.functional.one_hot(n,20).double()),1)
    common = torch.cat((base,valid.double(),null,mu,target),1)
    outputs = []
    for name,extra in zip(PROBES,(None,None,target,target-length,target-wrong,target-mu)):
        features = base if name=='flow' else common
        if extra is not None:
            features = torch.cat((features,extra.abs()*valid),1)
        design = scale(features,fit)
        beta = ridge(design[fit],y-center)
        scores = center+design[eval_mask]@beta
        require(torch.isfinite(scores).all(), 'Probe scores')
        outputs.append(scores.argmax(1))
    return torch.stack(outputs,1)


def analyze(ids, groups, labels, flow, n, meta, complete):
    size = len(ids)
    require(len(set(ids))==size==len(groups)==len(labels)==len(n)==len(flow)
            and all(groups) and all(ids), 'Duplicate or missing training IDs')
    folds = torch.tensor([fold(g) for g in groups])
    actual, null, valid = behavior(meta,n,complete)
    target = actual-null
    # No y enters direction, target, stratification, prediction, scaling, or controls.
    mu, length, one, missing, columns = fit_behavior(flow,n,target,valid,folds)
    mapping = donors(ids,groups,torch.where(complete,n,0),folds)
    matched = mapping>=0
    wrong = torch.zeros_like(mu)
    wrong[matched] = mu[mapping[matched]]
    fit, holdout = (folds==3)&matched, (folds==4)&matched
    clean = flow.double()
    pred = classify(clean.sign()*clean.abs().log1p(),n,valid,null,target,mu,length,wrong,
                    fit,holdout,torch.as_tensor(labels)[fit])
    hashes = [hashlib.sha256(row.tobytes()).digest() for row in flow.contiguous().numpy()]
    known = {h for h,f in zip(hashes,folds.tolist()) if f<4}
    results = []
    for i in torch.where(folds==4)[0].tolist():
        idx = int(mapping[i])
        def values(x):
            return [float(v) if ok else None for v,ok in zip(x[i],valid[i])]
        results.append(dict(sample_id=ids[i],group_id=groups[i],label=int(labels[i]),windows=int(n[i]),
            complete=bool(complete[i]),seen=hashes[i] in known, donor=ids[idx] if idx>=0 else None,
            observed=values(actual),null=values(null),expected=values(mu),length=values(length),
            column=values(one),missing=missing[i].tolist(),wrong=values(wrong) if idx>=0 else None))
    it = iter(pred.tolist())
    for row in results:
        row['pred'] = dict(zip(PROBES,next(it))) if row['donor'] else None
    require(next(it,None) is None, 'Probe output alignment')
    counts = {}
    for name,mask in [('A',folds<3),('B',folds==3),('C',folds==4)]:
        indices = torch.where(mask)[0].tolist()
        counts[name] = dict(n=len(indices),groups=len({groups[i] for i in indices}),
             ids_sha=digest('|'.join(ids[i] for i in indices)),eligible=valid[mask].sum(0).tolist(),
             matched=int((matched&mask).sum()),unmatched=int((valid[:,0]&~matched&mask).sum()) if name!='A' else None)
    require(sum(d['groups'] for d in counts.values())==len(set(groups)), 'Group crossing')
    return results,dict(splits=counts,group_overlap=0,single_columns=columns)
