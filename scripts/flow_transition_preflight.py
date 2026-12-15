"""F0-F4 zero-update preflight, using the frozen training and validation archives only."""
import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

import dpti_screen as screen
from dpti_replay import snapshot, check, dump, verify_frozen
from ordered_flow_context import OUT as E_OUT, mapping, summarize as summarize_e

OUT = 'flow_transition_preflight_v1'
LOCK = '3528f7146d4c913ea4a13f8fdcb064d9f88a0a76'
E = '7e957bf967fc89d957540102d99cfca20a41a73c'
FILES = ['summary.json','report.md','audit.json','e_readback.json','validation.jsonl.gz']
ARMS = ('F1','F2','F3','F4')
TOL = 1e-5


def readback(repo):
    v = snapshot(repo,'origin',E,E_OUT,['validation.jsonl.gz','summary.json','report.md','audit.json'])
    audit = v.json('audit.json')
    check(audit['passed'] and audit['source_commit']=='0dd8650ca84e993ae95139f5962a759b062d499b'
          and audit['test_reads']==audit['model_updates']==0, 'E binding')
    for k,h in audit['files'].items():
        check(screen.sha(v.data(k))==h,'E hash '+k)
    rows = v.rows('validation.jsonl.gz')
    stats = summarize_e(rows)
    ids = [r['sample_id'] for r in rows]
    j = mapping(ids,[r['windows'] for r in rows],[bool(r['pair']) for r in rows])
    check(all(ids[i]==r['donor_id'] for i,r in zip(j,rows)), 'E donor')
    check(stats==v.json('summary.json'), 'E recomputation')
    return rows, dict(commit=E, passed=True, files=audit['files'], n=len(rows),
                      scores=stats['scores'], joint=stats['E5']['common']['joint'])


def donors(ids, lengths):
    check(len(ids)==len(set(ids))==len(lengths), 'Duplicate or missing ID')
    groups = {}
    for i,n in enumerate(lengths.tolist()):
        groups.setdefault(n,[]).append(i)
    result = list(range(len(ids)))
    for g in groups.values():
        g.sort(key=lambda i:hashlib.sha256(('f-v1|'+ids[i]).encode()).digest())
        for i,j in zip(g,g[1:]+g[:1]):
            result[i] = j
    return torch.tensor(result)


def pool(x,n):
    return torch.segment_reduce(x,'sum',lengths=n,axis=0)/n.clamp_min(1)[:,None]


def scale(x,n,c,late):
    def mix(t,u):
        return F.gelu(t+u)-F.gelu(t)-F.gelu(u)
    if late:
        return mix(pool(x,n),c)
    return pool(mix(x,c.repeat_interleave(n,0)),n)


def layout(x,n):
    check(x.shape==(int(n.sum()),71) and bool((n>=0).all()) and bool(torch.isfinite(x).all()),'Invalid cache')
    idx = torch.where(x[:,70]==1)[0]
    owner = torch.repeat_interleave(torch.arange(len(n)),n)
    check(torch.equal(x[:,70].bool(), torch.cat([owner[1:]==owner[:-1],torch.zeros_like(owner[:1],dtype=torch.bool)]))
          and bool(((x[:,70]==0)|(x[:,70]==1)).all()),'Gap or cross-flow flag')
    d = x[:,64:68]
    check(bool(((d==0)|(d==1)).all()) and bool((d.sum(1)==1).all()),'Direction field')
    code = d.argmax(1)
    check(torch.equal(code[idx]%2,code[idx+1]//2),'Direction mismatch')
    return idx


class ConditionalTransitions(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(42).get_state())
            self.step = nn.Linear(70,16)
            self.pair = nn.Linear(32,16)
            self.context = nn.Linear(64,16,bias=False)
            self.out = nn.Linear(16,64,bias=False)
            nn.init.zeros_(self.out.weight)

    def forward(self,x,n,flow,packet_mean,other,arm):
        check(arm in ARMS,'Arm')
        left = layout(x,n)
        c = self.context(packet_mean if arm=='F1' else other if arm=='F4' else flow)
        a = F.gelu(self.step(x[:,:70]))
        b = F.gelu(self.pair(torch.cat([a[left],a[left+1]],1)))
        one = scale(a,n,c,arm=='F2')
        two = scale(b,(n-1).clamp_min(0),c,arm=='F2')
        return self.out((one+two)/(1+(n>1).float())[:,None])*(n>0)[:,None]


def synthetic():
    x = torch.zeros(2,16)
    x[0] = -1
    x[1] = 1
    n,c = torch.tensor([2]), torch.ones(1,16)
    a = scale(x,n,c,False)
    b = scale(torch.zeros_like(x),n,c,False)
    gap = float((a-b).abs().max())
    # Opposite unit conditions cancel on the symmetric bag because GELU(t)-GELU(-t)=t.
    mixed = float((a-b-scale(x,n,2*c,False)+scale(torch.zeros_like(x),n,2*c,False)).abs().max())
    check(gap>TOL and mixed>TOL and torch.equal(scale(x,n,c,True),scale(x*0,n,c,True)), 'Condition ineffective')
    t = torch.zeros(2,71)
    t[:,64] = 1
    for flag,counts in [(0,[2]),(1,[1,1])]:
        t[0,70] = flag
        try:
            layout(t,torch.tensor(counts))
        except ValueError:
            continue
        raise ValueError('Boundary accepted')
    return dict(equal_mean_gap=gap,mixed=mixed,invalid_chains_rejected=2)


def probe(model,module,cache,j):
    f = cache['features']
    n = f['lengths'][:512]
    x = f['transitions'][:int(n.sum())]
    flow,mean = f['flow'][:512], f['packet_mean'][:512]
    base = f['packet'][:512]+model.readout(mean,x,n)[0]
    check(bool((n==0).any() and (n==1).any() and (n>1).any()),'Probe support')
    shifts,grads = {},{}
    for arm in ARMS:
        clone = copy.deepcopy(module)
        with torch.no_grad():
            clone.out.weight[:16].copy_(torch.eye(16)*.01)
        shift = clone(x,n,flow,mean,f['flow'][j[:512]],arm)
        shifts[arm] = shift.detach()
        scores = model.fusion(flow,base+shift)[0]
        check(torch.equal(scores[n==0],model.fusion(flow,base)[0][n==0]),'Empty bypass')
        F.nll_loss(scores,torch.tensor(cache['labels'][:512],dtype=torch.long)).backward()
        grads[arm] = {k:float(p.grad.norm()) for k,p in clone.named_parameters()}
        check(all(0<v<float('inf') for v in grads[arm].values()),'Invalid gradient')
    gap = (shifts['F2']-shifts['F3']).abs().amax(1)
    check(float(gap[n==1].max())<=TOL and float(gap[n>1].max())>TOL,'Early versus late')
    return dict(gradient_norms=grads,single_max=float(gap[n==1].max()),multiple_max=float(gap[n>1].max()))


def coverage(n,j):
    return dict(n=len(n), no_step=int((n==0).sum()), one=int((n==1).sum()), multi=int((n>1).sum()),
                steps=int(n.sum()), pairs=int((n-1).clamp_min(0).sum()), donor_self=int((j==torch.arange(len(n))).sum()),
                donor_sha256=screen.sha(j.numpy().tobytes()))


@torch.no_grad()
def validate(model,module,cache,donor,gold,prior):
    f = cache['features']
    rows = []
    err = 0.
    off = 0
    for start in range(0,len(prior),16):
        s = slice(start,start+16)
        n = f['lengths'][s]
        x = f['transitions'][off:off+int(n.sum())]
        off += len(x)
        flow,mean = f['flow'][s],f['packet_mean'][s]
        base = f['packet'][s]+model.readout(mean,x,n)[0]
        z = model.fusion(flow,base)[0]
        ref = torch.tensor([r['logp']['B0'] for r in gold[s]])
        err = max(err,float((ref-z).abs().max()))
        check(torch.allclose(ref,z,atol=2e-4,rtol=2e-5),'Frozen scores')
        for arm in ARMS:
            d = module(x,n,flow,mean,f['flow'][donor[s]],arm)
            check(torch.equal(z,model.fusion(flow,base+d)[0]) and not d.count_nonzero(),'Zero residual')
        for k,r in enumerate(prior[s]):
            i = start+k
            check((cache['ids'][i],int(cache['labels'][i]),int(n[k]),int(z[k].argmax()))==
                  (r['sample_id'],r['label'],r['windows'],r['pred']['E0']) and
                  (gold[i]['sample_id'],gold[i]['label'],gold[i]['reference'])==
                  (r['sample_id'],r['label'],r['pred']['E0']),'Alignment')
            rows.append(dict(sample_id=r['sample_id'],label=r['label'],pred=r['pred']['E0'],
                             steps=int(n[k]),d4=bool(r['pair']),donor_id=cache['ids'][int(donor[i])]))
    check(off==len(f['transitions']),'Unconsumed transitions')
    return rows,err


def summarize(rows):
    check(len(rows)==len({r['sample_id'] for r in rows})==13446,'IDs')
    errors = [r for r in rows if r['label']!=r['pred']]
    check(len(errors)==210,'Baseline')
    def sub(rs):
        return dict(n=len(rs),single_or_more=sum(r['steps']>=1 for r in rs),
                    two_or_more=sum(r['steps']>=2 for r in rs),d4=sum(r['d4'] for r in rs))
    return {'all':sub(rows),'errors':sub(errors),
            **{a:sub([r for r in errors if (r['label'],r['pred'])==p]) for a,p in
               [('WebBased to Recon',(1,3)),('Recon to WebBased',(3,1))]}}


def report(stats):
    lines=['# Flow and transition preflight','',
           '|Subset|Total|One or more|Two or more|D4|','|---|---|---|---|---|']
    for k,v in stats.items():
        lines.append('|{}|{}|{}|{}|{}|'.format(k,v['n'],v['single_or_more'],v['two_or_more'],v['d4']))
    return '\n'.join(lines+['','F0–F4 reproduce Ordered. Single-step F2 and F3 coincide. Coverage alone does not imply benefit.',
                            'Zero updates and zero test reads. No promotion.',''])


def compute(repo,rev):
    torch.set_num_threads(1)
    prior,receipt = readback(repo)
    train,val,models,digests,gold = screen.load_inputs(repo)
    model = models['pair_true']
    module = ConditionalTransitions()
    checks = dict(synthetic=synthetic(),parameters=sum(p.numel() for p in module.parameters()))
    for name,cache in [('train',train),('val',val)]:
        n = cache['features']['lengths']
        donor = donors(cache['ids'],n)
        checks[name] = coverage(n,donor)
        print(name,checks[name],flush=True)
        if name=='train':
            layout(cache['features']['transitions'],n)
            checks['probe'] = probe(model,module,cache,donor)
    rows,err = validate(model,module,val,donor,gold,prior)
    verify_frozen(models,digests)
    stats = summarize(rows)
    b = io.BytesIO()
    with gzip.GzipFile(fileobj=b,mode='wb',mtime=0) as g:
        for r in rows:
            g.write(dump_line(r))
    audit = dict(passed=True,source_commit=rev,protocol=LOCK,seed=42,epoch=191,labels=screen.LABELS,
                 split=screen.SPLIT,inputs=screen.HASHES,train_hash=screen.TRAIN,reference=screen.PF,
                 checks=checks,zero_matches={a:len(rows) for a in ('F0',)+ARMS},max_source_error=err,
                 frozen=True,model_updates=0,test_reads=0,formal_predictions_changed=0)
    return {'audit.json':dump(audit),'summary.json':dump(stats),'report.md':report(stats).encode(),
            'validation.jsonl.gz':b.getvalue(),'e_readback.json':dump(receipt)}


def dump_line(row):
    return (json.dumps(row,separators=(',',':'))+'\n').encode()


if __name__=='__main__':
    out = Path(sys.argv[3])
    files = compute(Path(sys.argv[1]).resolve(),sys.argv[2])
    out.mkdir()
    for name,blob in files.items():
        (out/name).write_bytes(blob)
    print(files['report.md'].decode())
