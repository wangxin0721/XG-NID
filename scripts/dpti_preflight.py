"""Validation-only structural checks for the DPTI residual. No optimizer."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from dpti_replay import (inputs, plan, metrics, check, dump, verify_frozen,
                         REV, SPLIT, HASHES, LABELS, FILES, snapshot)

OUT = 'dpti_preflight_v1'
LOCK = 'a662495306e181a2e9cbfaaa1245d8a8135c7a5a'
ARMS = ('B1', 'B2', 'B3')
TOL = 1e-5


def projection():
    p = torch.nn.Linear(16, 64, bias=False)
    torch.nn.init.zeros_(p.weight)
    return p


def mixed(a, b, c, d):
    return ((a+b)-(c+d))/4


def features(layer, v):
    l, r, u, s = v.unbind(1)
    z = torch.zeros_like(l)

    def g(x, y):
        return F.gelu(layer.context(torch.cat((x, y), -1)))

    a, b, c, d = g(l, r), g(u, s), g(l, s), g(u, r)
    return dict(B1=(g(l,z)+g(u,z)+g(z,r)+g(z,s))/4,
                B2=((a+b)+(c+d))/4, B3=mixed(a,b,c,d))


def select(sid, x):
    pair = plan(sid, x.numpy())[1]['swaps']['D4']
    if pair:
        i,j = pair
        check(0 <= i and i+3 <= j and j+1 < len(x), 'Invalid pair')
        check(x[i,64:68].argmax()%2 == x[j,64:68].argmax()%2, 'Direction mismatch')
    return pair


def batch_features(layer, x, lengths, ids):
    check(len(ids)==len(lengths) and int(lengths.sum())==len(x), 'Invalid offsets')
    pairs, indices, owners = [], [], []
    off = 0
    for k,(sid,n) in enumerate(zip(ids,lengths.tolist())):
        pair = select(sid,x[off:off+n])
        pairs.append(pair)
        if pair:
            i,j = pair
            indices.append([off+i,off+i+1,off+j,off+j+1])
            owners.append(k)
        off += n
    out = {a:x.new_zeros((len(ids),16)) for a in ARMS}
    if not owners:
        return out,pairs,0.
    v = F.gelu(layer.edge(x[:,:70]))[torch.as_tensor(indices,dtype=torch.long)]
    h = features(layer,v)
    rev = features(layer,v[:,[0,3,2,1]])
    both = features(layer,v[:,[2,3,0,1]])
    error = 0.
    for a in ARMS:
        out[a][owners] = h[a]
        error = max(error,float((h[a]-both[a]).abs().max()),
                    float((h[a]-rev[a]*(-1 if a=='B3' else 1)).abs().max()))
    check(error<=TOL,'Exchange identity failed')
    return out,pairs,error


def synthetic(model):
    x = torch.zeros(5,71)
    x[:,0] = torch.arange(5)
    x[:,64] = 1
    x[:-1,70] = 1
    check(select('ok',x)==(0,3) and not select('short',x[1:]),'Overlap')
    bad=x.clone()
    bad[3:5,64]=0
    bad[3,65]=bad[4,66]=1
    check(not select('direction',bad),'Incompatible centers')
    for lengths in ([5],[2,3]):
        gap=x.clone()
        if lengths==[5]:
            gap[1,70]=0
        try:
            batch_features(model.readout,gap,torch.tensor(lengths),['a','b'][:len(lengths)])
        except ValueError as exc:
            check('Gap' in str(exc),'Unexpected rejection')
        else:
            raise ValueError('Broken continuity or boundary accepted')
    l,r,u,s=torch.randn(4,12,16)
    err=float(mixed(l+r,u+s,l+s,u+r).abs().max())
    check(err<TOL,'Additive cancellation')
    h=features(model.readout,torch.stack((l,r,u,s),1))
    flow,packet=torch.randn(2,12,64)
    grads={}
    for a in ARMS:
        p=projection()
        loss=F.nll_loss(model.fusion(flow,packet+p(h[a]))[0],torch.arange(12)%8)
        loss.backward()
        grads[a]=float(p.weight.grad.norm())
        check(0<grads[a]<float('inf'),'Missing gradient')
    return dict(additive_max_error=err,interaction_max=float(h['B3'].abs().max()),
                synthetic_gradient_norm=grads,overlap_direction_boundary_gap_checks=True)


@torch.no_grad()
def replay(cache,model,gold):
    f=cache['features']
    lengths=f['lengths']
    off=[0]+lengths.cumsum(0).tolist()
    check(len(lengths)==13446 and off[-1]==len(f['transitions']) and int(lengths.min())>=0,'Lengths')
    ref=iter(gzip.GzipFile(fileobj=io.BytesIO(gold)))
    heads={a:projection() for a in ARMS}
    probe=projection()
    probe.weight.normal_()
    rows=[]
    for start in range(0,len(lengths),16):
        stop=min(start+16,len(lengths))
        ids=cache['ids'][start:stop]
        n=lengths[start:stop]
        x=f['transitions'][off[start]:off[stop]]
        flow,packet,mean=[f[k][start:stop] for k in ('flow','packet','packet_mean')]
        base=packet+model.readout(mean,x,n)[0]
        h,pairs,err=batch_features(model.readout,x,n,ids)
        missing=torch.tensor([p is None for p in pairs])
        scores={'B0':model.fusion(flow,base)[0]}
        for a in ARMS:
            scores[a]=model.fusion(flow,base+heads[a](h[a]))[0]
            opened=model.fusion(flow,base+probe(h[a]))[0]
            check(torch.equal(scores[a],scores['B0']) and torch.equal(opened[missing],scores['B0'][missing]),
                  'Zero initialization or bypass')
        for k,sid in enumerate(ids):
            g=json.loads(next(ref))
            check(g['partition']=='val' and sid==g['sample_id'] and g['label']==cache['labels'][start+k],
                  'Validation identity')
            rows.append(dict(sample_id=sid,label=g['label'],reference=g['predictions']['T1'],
                             pair=pairs[k],exchange_max_batch=err,
                             norm={a:float(h[a][k].norm()) for a in ARMS},
                             logp={a:t[k].tolist() for a,t in scores.items()},
                             pred={a:int(t[k].argmax()) for a,t in scores.items()}))
        if stop%3200==0 or stop==13446:
            print('validation',stop,flush=True)
    check(not next(ref,None),'Extra rows')
    return rows


def summarize(rows):
    check(len(rows)==len({r['sample_id'] for r in rows})==13446,'ID count')
    eligible=[r for r in rows if r['pair']]
    check(len(eligible)==5734,'Coverage drift')
    for r in rows:
        for a in ('B0',)+ARMS:
            v=r['logp'][a]
            check(len(v)==8 and v==r['logp']['B0'] and v.index(max(v))==r['pred'][a]==r['reference'],'Scores')
    base=metrics(rows,'B0')
    check(base['errors']==210 and abs(base['macro_f1']-.97914033)<1e-8,'Baseline')
    stats={}
    for a in ARMS:
        norms=np.array([r['norm'][a] for r in eligible])
        check(norms.max()>TOL and all(r['norm'][a]==0 for r in rows if not r['pair']),'Invalid feature')
        stats[a]=dict(nonzero=int((norms>TOL).sum()),mean_norm=float(norms.mean()),
                      parameters=sum(p.numel() for p in projection().parameters()))
    return dict(baseline=base,eligible=len(eligible),fallback=len(rows)-len(eligible),
                exchange_max=max(r['exchange_max_batch'] for r in rows),tolerance=TOL,
                initial_max_score_error=0.,arms=stats)


def compute(repo,rev):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cache,models,digests,gold=inputs(repo)
    model=models['pair_true']
    tests=synthetic(model)
    rows=replay(cache,model,gold)
    verify_frozen(models,digests)
    s=summarize(rows)
    report=('# DPTI structural preflight\n\nOrdered seed42 epoch 191. Validation only. '
            'No training, no test reads. No evidence of accuracy gains from this check.\n\n'
            'All four outputs agree on 13446 rows. Open projection bypass verified. '
            'Gradient checks use synthetic inputs only.\n\n~~~json\n'+
            dump(dict(summary=s,checks=tests)).decode()+'~~~\n')
    packed=io.BytesIO()
    with gzip.GzipFile(fileobj=packed,mode='wb',mtime=0) as z:
        for r in rows:
            z.write(json.dumps(r,allow_nan=False,separators=(',',':')).encode()+b'\n')
    files={'summary.json':dump(s),'report.md':report.encode(),'validation.jsonl.gz':packed.getvalue()}
    files['audit.json']=dump(dict(passed=True,protocol=LOCK,code=rev,source=REV,split=SPLIT,
        inputs=HASHES,labels=LABELS,seed=42,epoch=191,torch=str(torch.__version__),
        frozen=True,model_digests=digests,checks=tests,validation_ids=len(rows),
        training_updates=0,test_reads=0,formal_predictions_changed=0,
        files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}))
    return files


if __name__=='__main__':
    repo,rev,out=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    files=compute(repo,rev)
    out.mkdir(exist_ok=False)
    for name,payload in files.items():
        (out/name).write_bytes(payload)
    print(files['report.md'].decode())
