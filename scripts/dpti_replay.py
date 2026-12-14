"""Frozen Ordered D0-D4 validation replay. No graph dataset or optimizer."""
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from class_candidate_evidence import snapshot
from run_transition_pair_cross_replay import restore_models, verify_frozen
from xgnid.packet_pooling import ordered_softmax
from xgnid.transition_pair_shuffle import derangement

REV = '74a3299fd7d14932d97797f3379519d6057de30a'
LOCK = '18045cc2f6400e5881f1265dd23e1bf24db1a3a9'
OUT = 'dpti_replay_v1'
FILES = ['summary.json', 'report.md', 'validation.jsonl.gz', 'audit.json']
LABELS = 'Benign WebBased Spoofing Recon Mirai Dos DDos BruteForce'.split()
ARMS = ['D0','D1','D1m','D2','D3','D4','opp','same','gap1','gap2']
MASKS = ['direction_time','time']
HASHES = {
    'frozen_val_features.pt':'cc5b6b4ec7df26a4365abbe9aa25503ecb842d14eb306beeaa2220f2eafa6cf7',
    'pair_true/best.pt':'80a07ff28aff1c27e3a698b6832fa3a1b07deeead913f4b02520e9ed3393d55d',
    'sample_diagnostics.jsonl.gz':'3c7f447bbdd8bff2e93dac0371e00fa61c6d55d676151a329dfa8adae0071864'}
SPLIT = 'a8ae9c934eec9fee970cc725e60051d0c709e0f16c7dda14749350ff2006975a'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def inputs(repo):
    blobs = {}
    for folder, names in [('transition_pair_shuffle_s42_v1',list(HASHES)[:2]),
                          ('transition_pair_cross_replay_s42_v1',list(HASHES)[2:])]:
        view = snapshot(repo,'origin',REV,folder,names)
        for k in names:
            check(view.verified[k]['sha256']==HASHES[k], 'Digest mismatch '+k)
            blobs[k] = view.tensor(k) if k.endswith('.pt') else view.data(k)
    cache = blobs['frozen_val_features.pt']
    source = cache['binding']['source']
    check(source['backbone_seed']==42 and source['split_id']==SPLIT and
          source['frozen_c_sha256']=='c29a6433880f6e5ad8a45d387abef07cf54f895277f9f89b313edecfa7feedc6','Wrong backbone')
    models,digests = restore_models({'pair_true':blobs['pair_true/best.pt']},
                                   {'checkpoint_epochs':{'pair_true':191}},'cpu')
    check(len(cache['ids'])==len(set(cache['ids']))==len(cache['labels'])==13446,'Invalid validation IDs')
    check(np.bincount(cache['labels']).tolist()==[2389,544,1739,2278,2400,1475,2388,233],'Label count')
    return cache, models, digests, blobs['sample_diagnostics.jsonl.gz']


def plan(sid,x):
    # Local indices refer to the left edge. Only a full contiguous archived chain is accepted.
    n = len(x)
    check(x.shape==(n,71) and n<=19 and np.isfinite(x).all() and
          np.array_equal(x[:,70],np.arange(n)<n-1),'Gap or invalid feature')
    codes = x[:,64:68]
    check(np.isin(codes,[0,1]).all() and (codes.sum(1)==1).all(),'Bad direction')
    d = codes.argmax(1)
    check(np.array_equal(d[:-1]%2,d[1:]//2),'Broken direction in native path')
    m = max(n-1,0)
    old = derangement(sid,'val',m,20261121)
    right = np.array(old,dtype=int)+1
    bad = d[:-1]%2 != d[right]//2
    rep = right==np.arange(m)
    counts = dict(moved=int((right!=np.arange(m)+1).sum()), conflict=int(bad.sum()),
                  repeat=int(rep.sum()),either=int((bad|rep).sum()),affected=int((bad|rep).any()))
    ia, ib = np.triu_indices(m,1)
    valid = (x[ia,:70]!=x[ib,:70]).any(1) & (x[ia+1,:70]!=x[ib+1,:70]).any(1)
    pairs = [(int(i),int(j)) for i,j in zip(ia[valid],ib[valid])]
    pairs.sort(key=lambda a:hashlib.sha256(f'v1:{sid}:{a[0]}:{a[1]}'.encode()).digest())
    same = [(i,j) for i,j in pairs if d[i]%2==d[j]%2]
    far = [(i,j) for i,j in same if j-i>=3]
    first = lambda a:next(iter(a),None)
    gaps = {j-i for i,j in far}
    opp = first((i,j) for i,j in pairs if j-i in gaps and d[i]%2!=d[j]%2)
    pick = {'D1m':first(pairs),'D2':first(same),'D3':first(p for p in same if p[1]-p[0]>=2),
            'D4':first(far),'opp':opp,'same':first(p for p in far if opp and p[1]-p[0]==opp[1]-opp[0]),
            'gap1':first(p for p in same if p[1]-p[0]==1),'gap2':first(p for p in same if p[1]-p[0]==2)}
    masks = {}
    for mask,start in zip(MASKS,[64,68]):
        masks[mask] = False
        if pick['D4']:
            i,j=pick['D4']
            masks[mask]=all(bool((x[i+k,start:69]!=x[j+k,start:69]).any()) for k in (0,1))
    mappings = {'D0':list(range(1,m+1)),'D1':right.tolist()}
    for arm,pair in pick.items():
        r = mappings['D0'].copy()
        if pair:
            i,j=pair
            r[i],r[j]=r[j],r[i]
            check(d[i]%2==d[j]%2 or arm in ('D1m','opp'),'Unexpected direction conflict')
            if arm in ('D3','D4','gap2','opp','same'):
                check(all(k!=v for k,v in enumerate(r)),'Self pairing')
            if arm in ('D4','opp','same'):
                check(j-i>=3,'Overlapping packets')
        mappings[arm]=r
    return mappings,dict(swaps=pick,D1_right=right.tolist(),old=counts,mask_varies=masks)


def midpoint(x,lengths,rows):
    adjusted=x[:,:70].clone()
    offset=0
    for row,n in zip(rows,lengths.tolist()):
        if row['swaps']['D4']:
            i,j=(offset+k for k in row['swaps']['D4'])
            check(offset<=i and i+3<=j and j+1<offset+n,'Invalid disjoint centers')
            shift=x[i+1:j+1,:70].double().sum(0)/2
            shift[64:69]=0
            for k,sign in [(i,1),(i+1,-1),(j,-1),(j+1,1)]:
                adjusted[k]=(x[k,:70].double()+sign*shift).float()
            gap=adjusted[i+1:j+1].double().sum(0)
            gap[64:69]=0
            check(float(gap.abs().max())<=2e-6*(1+float(x[i:j+2,:70].abs().max())),
                  'Reconstructed centers differ')
        offset+=n
    return adjusted


def masked(model, flow, packet, mean, x, lengths, right, mask, mid=None):
    # Rebuild only the two-step values. Keep the one-step pool and query untouched.
    layer=model.readout
    owner=torch.repeat_interleave(torch.arange(len(lengths)),lengths)
    left=torch.where(x[:,70].bool())[0]
    query=layer.query(mean)
    def pool(v,g,c):
        weights=ordered_softmax((v*query[g]).sum(-1,keepdim=True)/4,g,c)
        return torch.segment_reduce(v*weights,'sum',lengths=c,axis=0)
    pooled=pool(F.gelu(layer.edge(x[:,:70])),owner,lengths)
    if len(left):
        z=x[:,:70].clone()
        if mask=='midpoint':
            z=mid
        elif mask:
            z[:,:64 if mask=='direction_time' else 68]=0
            z[:,69]=0
        v=F.gelu(layer.edge(z))
        h=F.gelu(layer.context(torch.cat([v[left],v[right]],1)))
        g=owner[left]
        count=torch.bincount(g,minlength=len(lengths))
        pooled=(pooled+pool(h,g,count))/(1+(count>0).float())[:,None]
    return model.fusion(flow,packet+layer.output(pooled))[0]


@torch.inference_mode()
def replay(cache, model, gold):
    f=cache['features']
    lengths=f['lengths']
    x=f['transitions']
    check(len(lengths)==13446 and int(lengths.sum())==len(x) and int(lengths.min())>=0,'Lengths')
    offsets=[0]+lengths.cumsum(0).tolist()
    ref=iter(gzip.GzipFile(fileobj=io.BytesIO(gold)))
    records=[]
    for start in range(0,len(lengths),16):
        stop=min(len(lengths),start+16)
        maps={a:[] for a in ARMS}
        batch=[]
        for i in range(start,stop):
            sid=cache['ids'][i]
            y=cache['labels'][i]
            g=json.loads(next(ref))
            check(g['partition']=='val' and g['sample_id']==sid and g['label']==y,'Unaligned validation')
            m,row=plan(sid,x[offsets[i]:offsets[i+1]].numpy())
            check(row['D1_right']==g['pairing']['shuffled_right_local'] and
                  g['pairing']['valid_pairs']==int(lengths[i]),'D1 index mismatch')
            for a in ARMS:
                maps[a].extend(k+offsets[i]-offsets[start] for k in m[a])
            batch.append(dict(row,sample_id=sid,label=y,reference=[g['predictions'][k] for k in ('T1','T2')]))
        flow,packet,mean=[f[k][start:stop] for k in ('flow','packet','packet_mean')]
        tx=x[offsets[start]:offsets[stop]]
        size=lengths[start:stop]
        mid=midpoint(tx,size,batch)
        scores={}
        for a,idx in maps.items():
            right=torch.tensor(idx,dtype=torch.long)
            delta=model.readout(mean,tx,size,context_right=right)[0]
            scores[a]=model.fusion(flow,packet+delta)[0]
            if a in ('D0','D4'):
                args=flow,packet,mean,tx,size,right
                check(torch.equal(masked(model,*args,None),scores[a]),'Context reconstruction failed')
                for mask in MASKS:
                    scores[mask+'_'+a]=masked(model,*args,mask)
                scores['midpoint_'+a]=masked(model,*args,'midpoint',mid)
        check(all(t.shape==(stop-start,8) and torch.isfinite(t).all() for t in scores.values()),'Bad scores')
        for k,r in enumerate(batch):
            r['logp']={a:t[k].tolist() for a,t in scores.items()}
            r['pred']={a:int(t[k].argmax()) for a,t in scores.items()}
            check([r['pred'][a] for a in ['D0','D1']]==r['reference'],'Native or old shuffle changed')
            for a,p in r['swaps'].items():
                if not p:
                    check(r['logp'][a]==r['logp']['D0'],'Invalid fallback')
            if not r['swaps']['D4']:
                check(r['logp']['midpoint_D0']==r['logp']['midpoint_D4']==r['logp']['D0'],'Center fallback')
            for mask in MASKS:
                if not r['mask_varies'][mask]:
                    # Equal left vectors can reorder a sum even when its real value is invariant.
                    base,swap=(r['logp'][mask+'_'+a] for a in ('D0','D4'))
                    check(np.allclose(base,swap,atol=2e-5,rtol=1e-5) and
                          r['pred'][mask+'_D4']==r['pred'][mask+'_D0'],'Masked swap without signal')
        records.extend(batch)
        if stop%3200==0 or stop==13446:
            print('validation',stop,flush=True)
    check(not next(ref,None),'Unexpected reference rows')
    return records

def metrics(rows,a):
    cm=np.zeros((8,8),dtype=int)
    for r in rows:
        cm[r['label'],r['pred'][a]]+=1
    f1=2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)
    return dict(macro_f1=float(f1.mean()),f1=dict(zip(LABELS,f1.tolist())),confusion=cm.tolist(),
                errors=int(cm.sum()-cm.trace()),web_recon=[int(cm[1,3]),int(cm[3,1])],
                benign_spoof=[int(cm[0,2]),int(cm[2,0])])


def compare(rows,a,b):
    # first minus second
    if not rows:
        return {'n':0}
    x,y=[np.array([r['logp'][k] for r in rows]) for k in (a,b)]
    truth=np.array([r['label'] for r in rows])
    i,j=x.argmax(1),y.argmax(1)
    return dict(n=len(rows),changed=int((i!=j).sum()),repairs=int(((i==truth)&(j!=truth)).sum()),
                regressions=int(((i!=truth)&(j==truth)).sum()),
                wrong_switch=int(((i!=j)&(i!=truth)&(j!=truth)).sum()),
                mean_abs_logp=float(np.abs(x-y).mean()),
                same_swap=sum(r['swaps'].get(a)==r['swaps'].get(b) for r in rows) if a in ARMS[2:] and b in ARMS[2:] else None)


def summarize(rows):
    old=sum((Counter(r['old']) for r in rows),Counter())
    check(old==dict(moved=121705,conflict=14288,repeat=7522,either=20723,affected=5644),'D1 counts')
    scores={a:metrics(rows,a) for a in rows[0]['pred']}
    check(abs(scores['D0']['macro_f1']-.9791403291717622)<1e-10 and scores['D0']['errors']==210,'Ordered mismatch')
    common=[r for r in rows if r['swaps']['D4']]
    check(len(common)==5734,'D4 coverage differs')
    tables={}
    def add(group,sub,a,b):
        tables[group+' '+a+'-'+b]=compare(sub,a,b)
    for a in ARMS[1:6]:
        add('full',rows,'D0',a)
    for a in ARMS[2:6]:
        add('eligible',[r for r in rows if r['swaps'][a]],'D0',a)
        add('common',common,'D0',a)
    for a,b in zip(ARMS[2:5],ARMS[3:6]):
        add('common',common,a,b)
    for a,b in [('opp','same'),('gap1','gap2'),('gap2','D4')]:
        sub=[r for r in rows if r['swaps'][a] and r['swaps'][b]]
        for x,y in [('D0',a),('D0',b),(a,b)]:
            add(a+'_'+b,sub,x,y)
    for mask in MASKS:
        a,b=mask+'_D0',mask+'_D4'
        add('common',common,a,b)
        sub=[r for r in common if r['mask_varies'][mask]]
        add(mask,sub,'D0','D4')
        add(mask,sub,a,b)
    for k in (0,1):
        add('old_affected_'+str(k),[r for r in rows if r['old']['affected']==k],'D0','D1')
    add('exploratory',common,'midpoint_D0','midpoint_D4')
    add('distribution_shift',common,'D0','midpoint_D0')
    # Exact enumeration of independent Rademacher variables; no trained representations.
    from itertools import product
    x,y,z,w=np.array(list(product([-1,1],repeat=4))).T
    corr=lambda a,b:round(float(np.corrcoef(a,b)[0,1]),8)
    null={'shared':corr(y-x,z-y),'disjoint':corr(y-x,w-z)}
    check(null=={'shared':-.5,'disjoint':0},'Synthetic negative control')
    noise={mask:max(max(abs(a-b) for a,b in zip(r['logp'][mask+'_D4'],r['logp'][mask+'_D0']))
                    for r in rows if not r['mask_varies'][mask]) for mask in MASKS}
    return dict(n=len(rows),historical=dict(old),scores=scores,paired=tables,synthetic=null,
                mask_invariant_max_error=noise,mask_atol=2e-5,mask_rtol=1e-5,
                eligible_errors=sum(r['label']!=r['pred']['D0'] for r in common),
                model_updates=0,test_reads=0,formal_predictions_changed=0)


def report(s):
    lines=['# Ordered seed42 · D0–D4 validation replay','',
           'Epoch 191. No training, test reads or production changes. Rows compare first minus second.',
           'D1 is historical. D1m to D4 exchange exactly two right slots per eligible flow.',
           'Common uses the same '+str(s['paired']['common D0-D4']['n'])+' flows, including '+
           str(s['eligible_errors'])+' Ordered errors. All other flows fall back for D4.',
           'Historical checks: '+json.dumps(s['historical']),'',
           '|Arm|Macro-F1 % (all)|Errors|Web→Recon|Recon→Web|Benign→Spoof|Spoof→Benign|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for a in ARMS[:6]:
        m=s['scores'][a]
        lines.append('|'+a+'|%.6f|'%(100*m['macro_f1'])+'|'.join(map(str,[m['errors']]+m['web_recon']+m['benign_spoof']))+'|')
    lines+=['','|Subset and comparison|N|Changed|Repaired|Regressed|Wrong→wrong|Mean abs Δlogp|Identical swap|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,t in s['paired'].items():
        if not t['n']:
            lines.append('|'+key+'|0|—|—|—|—|—|—|')
        else:
            lines.append('|'+key+'|{n}|{changed}|{repairs}|{regressions}|{wrong_switch}|{mean_abs_logp:.8f}|{same_swap}|'.format(**t))
    lines+=['','## Interpretation limits',
            'opp/same matches the gap (≥3) while changing direction compatibility. gap1 repeats an edge, '
            'gap2 shares one packet, D4 uses disjoint triples. Gap also changes, so these comparisons do not identify isolated causal effects.',
            'direction_time removes both signed differences in the context branch. time also removes direction. '
            'Each mask has a separate baseline. Masking is out of distribution. Single-step values and the original query retain information.',
            'Independent binary example: shared differences correlate −0.5, disjoint differences 0. '
            'This is an algebraic control, not a measured class effect.',
            'Exploratory midpoint uses the average center for both triples in H2 and log length after the first masked analysis. '
            'Distribution shift is reported separately. It does not remove upstream graph dependence.',
            'Fixed-weight sensitivity cannot establish training benefit. No promotion or change to the original gate.']
    return '\n'.join(lines)+'\n'


def dump(obj):
    return (json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()


def compute(repo,rev):
    torch.set_num_threads(1)
    cache,models,digests,gold=inputs(repo)
    rows=replay(cache,models['pair_true'],gold)
    verify_frozen(models,digests)
    s=summarize(rows)
    buf=io.BytesIO()
    with gzip.GzipFile(fileobj=buf,mode='wb',mtime=0,compresslevel=5) as z:
        for r in rows:
            z.write((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode())
    files={'summary.json':dump(s),'report.md':report(s).encode(),'validation.jsonl.gz':buf.getvalue()}
    audit=dict(passed=True,protocol=LOCK,addendum='e4736bbe4e20f7e6de19ff073fa98f640d163de7',
               code=rev,source=REV,split=SPLIT,inputs=HASHES,labels=LABELS,
               seed=42,epoch=191,torch=str(torch.__version__),model_digests=digests,
               frozen=True,validation_ids=13446,native_and_shuffle_matches=13446,
               training_updates=0,test_reads=0,formal_predictions_changed=0,
               files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    files['audit.json']=dump(audit)
    return files


if __name__=='__main__':
    repo,rev,out=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    files=compute(repo,rev)
    out.mkdir(exist_ok=False)
    for k,v in files.items():
        (out/k).write_bytes(v)
    print(files['report.md'].decode())
