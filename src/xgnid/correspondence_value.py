"""Y. Nested B-only message forecasts and receiver-conditioned value supervision."""
from collections import defaultdict
import hashlib

import numpy as np
import torch

from . import residual_evidence as x

LOCK = '104d1c6968bef38a8ab51882a43f91175d7464ec'
FAMILIES, PATHS, EPS = x.FAMILIES, x.PATHS, x.EPS
RIDGE, DRAWS, BOOT = .001, 32, 1000
HEADS = ('Y','M','Raw','Total')
require = x.require


def seed(s):
    return int(hashlib.sha256(('42|Y|'+s).encode()).hexdigest()[:16],16)


def key(row, name, outer=False):
    fields = PATHS[name][2]
    return tuple(row[f] for f in fields)+((row['fold'],) if outer else ())


def shard(row, name):
    return seed(name+'|'+str(key(row,name)))%5


def plan(rows):
    """Each held fold is absent from the entire nuisance and message pipeline."""
    buckets = np.array([r['fold'] for r in rows])
    groups = np.array([r['group_id'] for r in rows])
    require(set(buckets)==set(range(5)),'Y requires all B folds')
    parts = []
    for j in range(5):
        train,test = np.flatnonzero(buckets!=j),np.flatnonzero(buckets==j)
        require(not set(groups[train]) & set(groups[test]),'B outer group leak')
        order = np.r_[train,test]
        inner = []
        for k in range(5):
            if k==j:
                continue
            a = np.flatnonzero(buckets[train]!=k)
            b = np.flatnonzero(buckets[train]==k)
            require(not set(groups[train[a]]) & set(groups[train[b]]),'B inner group leak')
            inner.append((torch.from_numpy(a),torch.from_numpy(b)))
        inner.append((torch.arange(len(train)),torch.arange(len(train),len(rows))))
        require(torch.equal(torch.cat([h for _,h in inner]).sort().values,torch.arange(len(rows))),
                'Nested OOF coverage')
        parts.append((order,inner))
    return parts


def predict_fold(r,s,valid,width,inner,labels,family):
    """q and g are out of inner fold on fit rows. Only outer-fit labels are accepted."""
    n = len(labels)
    require(len(inner[-1][0])==n and len(r)>n, 'Wrong nested labels')
    target = torch.nn.functional.one_hot(labels,8).double()
    q = r.new_zeros(len(r),8)
    residual = torch.zeros_like(s)
    ok = torch.zeros_like(valid)
    for a,b in inner:
        q[b] = x.forecast(r[a],target[a],r[b],family)
        for j in range(0,s.shape[1],width):
            train,held = a[valid[a,j]],b[valid[b,j]]
            if not len(train) or not len(held):
                continue
            cols = slice(j,j+width)
            t = s[train,cols]
            pred = x.forecast(r[train],t,r[held],family)
            residual[held,cols] = s[held,cols]-pred
            ok[held,cols] = torch.std_mean(t,0,unbiased=False)[0]>1e-10
    msg = x.message(residual,target-q[:n],ok,valid.any(1))
    require(torch.isfinite(msg).all() and not msg[~valid[n:].any(1)].any(),'Nested message mask')
    return torch.stack((q[n:],q[n:]+msg),1).numpy()


@torch.no_grad()
def nested(table,rows,labels):
    require(len(rows)==len(labels)==len(table['D']) and labels.dtype==torch.long,'B only')
    raw,masks = x.planes(table)
    parts = plan(rows)
    out = np.empty((len(rows),len(FAMILIES),len(PATHS),2,8))
    audit = []
    for j,(ix,inner) in enumerate(parts):
        n = len(inner[-1][0])
        fit = labels[ix[:n]]
        audit.append(dict(outer=j,train=n,held=len(ix)-n,overlap=0,
                          classes=torch.bincount(fit,minlength=8).tolist(),
                          inner=[[len(a),len(b)] for a,b in inner[:-1]]))
        for k,(name,(block,receiver,_,_)) in enumerate(PATHS.items()):
            r,s,v = table[receiver][ix],raw[block][ix],masks[block][ix]
            for h,family in enumerate(FAMILIES):
                out[ix[n:],h,k] = predict_fold(r,s,v,{'X':33,'P':16,'Y':3}[block],inner,fit,family)
        print('Y3 nested B fold',j+1,'/ 5 held',len(ix)-n,flush=True)
    return out,audit


def cells(rows,name,use,outer=False):
    """All legal alternatives. No label participates in constructing pools."""
    pools=defaultdict(list)
    sender=PATHS[name][3]
    for j in np.flatnonzero(use):
        pools[key(rows[j],name,outer)].append(int(j))
    good=[]
    count=dict(rows=int(np.sum(use)),strata=len(pools),no_peer=0,same_sender=0,supported=0)
    for ix in pools.values():
        if len(ix)<2 or len({rows[j]['group_id'] for j in ix})<2:
            count['no_peer']+=len(ix)
        elif len({rows[j][sender] for j in ix})<2:
            count['same_sender']+=len(ix)
        else:
            good.append(np.array(ix))
    count['supported']=len(good)
    return good,count


def values(rows,name,q,z,use,outer=False):
    """Compute exact all-donor expectations using cell totals less the whole source group."""
    n=len(rows)
    require(q.shape==z.shape==(n,8) and np.isfinite(z).all() and np.isfinite(q).all(),'Y scores')
    y=np.array([r['label'] for r in rows])
    require(((y>=0)&(y<8)).all(),'Class bounds')
    target=np.eye(8)[y]
    result=np.full((n,4),np.nan)
    a=np.square(target-q).sum(1)-np.square(target-z).sum(1)
    result[use,0]=a[use]
    bins,count=cells(rows,name,use,outer)
    eligible=[]
    partners=np.zeros(n,dtype=int)
    for ix in bins:
        require(np.max(np.abs(q[ix]-q[ix[0]]))<1e-9,'Receiver changed in stratum')
        _,g=np.unique([rows[j]['group_id'] for j in ix],return_inverse=True)
        g=g.reshape(-1)
        number=len(ix)-np.bincount(g)[g]
        sender=np.asarray([rows[j][PATHS[name][3]] for j in ix])
        # A source group can contain the only variation. Such a row has no
        # different sender outside its own group, even in a varying cell.
        _,sc=np.unique(sender,return_inverse=True)
        sc=sc.reshape(-1)
        _,pair=np.unique(np.column_stack((g,sc)),axis=0,return_inverse=True)
        pair=pair.reshape(-1)
        different=number > np.bincount(sc)[sc]-np.bincount(pair)[pair]
        count['same_sender']+=int((~different).sum())
        partners[ix[different]]=number[different]
        def mean_except(v):
            sums=np.zeros((g.max()+1,v.shape[1]))
            np.add.at(sums,g,v)
            return (sums.sum(0)-sums[g])/number[:,None]
        zz,yy=z[ix],target[ix]
        mu,pi=mean_except(zz),mean_except(yy)
        norm=mean_except(np.square(zz).sum(1,keepdims=True)).ravel()
        # E[L(z_j,w)] - L(z_i,w), for the same legal j under both references.
        def delta(w):
            return norm-2*(mu*w).sum(1)+(w*w).sum(1)-np.square(zz-w).sum(1)
        v,b=delta(yy),delta(pi)
        t=2*((yy-pi)*(zz-mu)).sum(1)
        require(np.allclose(v-b,t,atol=1e-9,rtol=1e-10),'Class reference identity')
        supported=ix[different]
        result[supported,1:]=np.stack((v,b,t),1)[different]
        if len(set(y[supported]))>1:
            eligible.append(supported)
        if len(set(y[ix]))==1:
            require(np.max(abs(t))<1e-9,'Single-label null drift')
    count.update(effective_rows=int((partners>0).sum()),mixed=len(eligible),
                 mixed_rows=sum(map(len,eligible)),legal_directed_pairs=int(partners.sum()))
    require(count['rows']==count['no_peer']+count['same_sender']+count['effective_rows'],'Coverage')
    return result,partners,eligible,count


def features(q,z):
    """Features available for one row at inference. The siblings have the same width."""
    rng=np.random.default_rng(42)
    a,b,c=rng.standard_normal((3,8,64))/np.sqrt(8.)
    r,m=np.tanh(q),np.tanh(z-q)
    common=np.hstack((r,m,abs(m)))
    h=np.tanh(m@a)
    return (np.hstack((common,h*np.tanh(r@c))),np.hstack((common,h*np.tanh(m@b))))


def weights(y):
    _,inv,n=np.unique(y,return_inverse=True,return_counts=True)
    return 1./(len(n)*n[inv.reshape(-1)])


def project(plane,idx,tar,w,hold):
    """One column per target, identical fit, scaling and evaluation population."""
    a=plane[idx]
    center=w@a
    sd=np.sqrt(w@np.square(a-center))
    scale=np.where(sd>1e-10,sd,1.)
    t=(a-center)/scale
    mean=w@tar
    normal=t.T@(t*w[:,None])
    normal.flat[::normal.shape[0]+1]+=RIDGE
    beta=np.linalg.solve(normal,t.T@((tar-mean)*w[:,None]))
    p=mean+((plane[hold]-center)/scale)@beta
    require(np.isfinite(p).all(),'Nonfinite value forecast')
    return p


def forecasts(b,c_keys,bq,bz,cq,cz,name):
    """No held labels, pool statistics, templates or identities reach the forecast design."""
    require(all(set(r)==set(PATHS[name][2]) for r in c_keys),'Unexpected held metadata')
    use=np.array([name!='payload' or bool(r['filled']) for r in b])
    vals,_,mixed,support=values(b,name,bq,bz,use,True)
    y=np.asarray([r['label'] for r in b])
    full,add=features(np.vstack((bq,cq)),np.vstack((bz,cz)))
    require(full.shape==add.shape==(len(b)+len(c_keys),88),'Y matched budgets')
    shards=np.array([shard(r,name) for r in c_keys])
    specs=[]
    out=np.full((len(c_keys),2,len(HEADS)+DRAWS),np.nan)
    for j in range(-1,5):
        held=np.where(shards==j)[0] if j>=0 else np.arange(len(c_keys))
        if not len(held):
            continue
        pools=[g for g in mixed if j<0 or shard(b[g[0]],name)!=j]
        keys={key(b[g[0]],name) for g in pools}
        overlap=keys.intersection(key(c_keys[i],name) for i in held)
        require(j<0 or not overlap,'Y purged structure overlap')
        specs.append(dict(shard=j,fit_cells=len(pools),structures=len(keys),fit_rows=sum(map(len,pools)),
                          held=len(held),overlap=len(overlap),supported=len(pools)>=2))
        if len(pools)<2:
            continue
        idx=np.concatenate(pools)
        wt=np.concatenate([weights(y[g]) for g in pools])/len(pools)
        require(abs(wt.sum()-1)<1e-10,'Y weighting')
        perm=np.empty((len(b),DRAWS))
        for g in pools:
            rng=np.random.default_rng(seed(name+'|null|'+str(key(b[g[0]],name,True))))
            perm[g]=vals[g,3][np.argsort(rng.random((len(g),DRAWS)),axis=0,kind='stable')]
        tar=np.column_stack((vals[idx][:,[3,1,0]],perm[idx]))
        h=held+len(b)
        py=project(full,idx,tar,wt,h)
        pm=project(add,idx,tar[:,:1],wt,h)
        out[held,int(j>=0)]=np.column_stack((py[:,0],pm,py[:,1:]))
    return out,dict(support=support,fits=specs)
