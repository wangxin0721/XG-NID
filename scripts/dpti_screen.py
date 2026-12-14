"""DPTI seed42 projection-only screen. Explicit train/validation archive allowlist."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from dpti_preflight import (inputs, batch_features, projection, verify_frozen, snapshot,
                            check, dump, ARMS, TOL, REV, HASHES, SPLIT, LABELS)

LOCK='7aeea720f82bd01f8eb3846fec8d40a74e29ecdc'
PF='7bab721e1d1c79ccdcd6108c9e6388e863312db6'
TRAIN='d40688d067cb77ab4f1d96f8cfc58e99f5bf41b45cb72733bb08e7932bb7fd3d'
TRAIN_PLAN='1999ea2fc1204c8768d04b3e0b7097cb79c003c8bdd0f8f241f9ad4a02bf2f95'
OUT='dpti_screen_v1'
ALL=('B0',)+ARMS
PAIRS=[('B3','B2'),('B3','B1')]+[(a,'B0') for a in ARMS]
FILES=['config.json','checks.json','history.json','summary.json','report.md',
       'selected.jsonl.gz','recovery.pt','status.json']


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(path, data):
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_bytes(data)
    tmp.replace(path)


def config(rev):
    return dict(code=rev,protocol=LOCK,preflight=PF,source=REV,train_sha=TRAIN,
                inputs=HASHES,split=SPLIT,classes=LABELS,seed=42,epoch_source=191,
                epochs=30,batch=512,lr=1e-4,optimizer='Adam',loss='mean NLL',
                torch=str(torch.__version__),test_reads=0,train_pairs_sha=TRAIN_PLAN,
                parameters_per_projection=1024,betas=[0.9,0.999],eps=1e-8,weight_decay=0,
                selection='max val macro F1 incl epoch 0, earliest tie',
                gate_pp={'over_best_control':0.05,'max_class_drop':0.20,'strictly_above_B0':True})


def load_inputs(repo):
    receipt='publication/github_audit.json'
    pred='validation.jsonl.gz'
    view=snapshot(repo,'origin',PF,'dpti_preflight_v1',[receipt,pred])
    audit=view.json(receipt)
    check(audit['passed'] and audit['recomputed'] and audit['test_reads']==audit['model_updates']==0
          and audit['source_commit']=='96ccc8c95b6a2b8e80eaf08b227a6f3af0ac2865'
          and audit['result_commit']=='3208bb1c1972a6d52c0f80f81ec76c5475059fb3'
          and sha(view.data(pred))==audit['sha256'][pred],'Wrong preflight')
    gold=[json.loads(line) for line in gzip.decompress(view.data(pred)).splitlines()]
    val,models,digests,_=inputs(repo)
    name='frozen_train_features.pt'
    src=snapshot(repo,'origin',REV,'transition_pair_shuffle_s42_v1',[name])
    check(src.verified[name]['sha256']==TRAIN,'Wrong training cache')
    train=src.tensor(name)
    check(train['binding']['source']==val['binding']['source'],'Backbone mismatch')
    check(len(train['ids'])==len(set(train['ids']))==107621 and
          not set(train['ids']).intersection(val['ids']) and len(gold)==13446,'ID mismatch')
    check(torch.bincount(torch.tensor(train['labels'])).tolist()==
          [19112,4359,13914,18224,19200,11802,19140,1870],'Class counts')
    return train,val,models,digests,gold


@torch.no_grad()
def prepare(cache,model,gold=None):
    f=cache['features']
    lengths=f['lengths']
    offsets=[0]+lengths.cumsum(0).tolist()
    check(len(lengths)==len(cache['ids'])==len(cache['labels']) and int(lengths.min())>=0
          and offsets[-1]==len(f['transitions']),'Offsets')
    total=len(lengths)
    pairs=[]
    chunks=[]
    step=16 if gold else 512
    for i in range(0,total,step):
        j=min(i+step,total)
        x=f['transitions'][offsets[i]:offsets[j]]
        size=lengths[i:j]
        h,positions,_=batch_features(model.readout,x,size,cache['ids'][i:j])
        pairs.extend(positions)
        base=f['packet'][i:j]+model.readout(f['packet_mean'][i:j],x,size)[0]
        chunks.append(dict(base=base,**h))
        if j%16384==0 or j==total:
            print('val' if gold else 'train',j,total,flush=True)
    d={k:torch.cat([r[k] for r in chunks]) for k in chunks[0]}
    d.update(flow=f['flow'][:total],ids=cache['ids'][:total],y=torch.tensor(cache['labels'][:total]),
             pair=pairs,eligible=torch.tensor([bool(p) for p in pairs]))
    check(all(torch.isfinite(d[k]).all() for k in ('base','flow')+ARMS),'Invalid features')
    if gold:
        for k,r in enumerate(gold[:total]):
            check((d['ids'][k],int(d['y'][k]),list(pairs[k]) if pairs[k] else None)==
                  (r['sample_id'],r['label'],r['pair']),'Preflight alignment')
        d['reference']=torch.tensor([r['reference'] for r in gold[:total]])
        d['archived_scores']=torch.tensor([r['logp']['B0'] for r in gold])
    return d


def forward(model,d,arm,p,idx):
    packet=d['base'][idx]
    if arm!='B0':
        packet=packet+p(d[arm][idx])
    return model.fusion(d['flow'][idx],packet)[0]


def optimizer(p):
    return torch.optim.Adam(p.parameters(),lr=1e-4)


def probe(model,d,idx):
    results={}
    for a in ARMS:
        p=projection()
        opt=optimizer(p)
        loss=F.nll_loss(forward(model,d,a,p,idx),d['y'][idx])
        loss.backward()
        opt.step()
        grad=float(p.weight.grad.norm())
        change=float(p.weight.detach().norm())
        check(0<grad<float('inf') and 0<change<float('inf'),'Probe failed '+a)
        mask=~d['eligible'][idx]
        check(mask.any() and torch.equal(forward(model,d,a,p,idx)[mask],
              forward(model,d,'B0',None,idx)[mask]),'Bypass')
        results[a]=dict(gradient=grad,change=change)
    return results


@torch.no_grad()
def predict(model,val,a,p):
    z=torch.cat([forward(model,val,a,p,slice(i,i+16)) for i in range(0,len(val['ids']),16)])
    check(torch.isfinite(z).all(),'Nonfinite validation')
    return z


def metrics(y,z):
    pred=z.argmax(1)
    cm=torch.bincount(y*8+pred,minlength=64).reshape(8,8)
    f=2*cm.diag().double()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    return dict(macro=float(f.mean()),f1=dict(zip(LABELS,f.tolist())),confusion=cm.tolist(),
                errors=int((pred!=y).sum()),nll=float(F.nll_loss(z,y)),
                web_recon=[int(cm[1,3]),int(cm[3,1])])


def precheck(model,tr,val):
    z=predict(model,val,'B0',None)
    plan_sha=sha(dump(list(zip(tr['ids'],tr['pair']))))
    check(plan_sha==TRAIN_PLAN and int(tr['eligible'].sum())==45592,'Training pair drift')
    check(torch.equal(z.argmax(1),val['reference']) and int(val['eligible'].sum())==5734
          and abs(metrics(val['y'],z)['macro']-.97914033)<1e-8,'Baseline drift')
    check(torch.allclose(z,val['archived_scores'],atol=1e-5,rtol=1e-5),'Preflight scores drift')
    for a in ARMS:
        check(torch.equal(z,predict(model,val,a,projection())),'Zero-round mismatch')
    idx=torch.randperm(len(tr['ids']),generator=torch.Generator().manual_seed(42))[:512]
    return dict(passed=True,zero_matches=len(z),probe=probe(model,tr,idx),
                model_updates=0,train_pairs=int(tr['eligible'].sum()),
                train_plan_sha=plan_sha,archived_max_error=float((z-val['archived_scores']).abs().max()),
                val_pairs=int(val['eligible'].sum()),test_reads=0)


def orders(n):
    gen=torch.Generator().manual_seed(42)
    for _ in range(30):
        yield torch.randperm(n,generator=gen)


def score(model,val,heads):
    return {a:metrics(val['y'],predict(model,val,a,p)) for a,p in heads.items()}


def run_epochs(model,tr,val,out,binding):
    heads={a:projection() for a in ARMS}
    opt={a:optimizer(p) for a,p in heads.items()}
    path=out/'recovery.pt'
    history=[]
    weights=[]
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=True)
        check(state['binding']==binding,'Resume binding')
        weights,history=state['weights'],state['history']
        check(1<=len(history)==len(weights)<=31,'Resume length')
        for a in ARMS:
            heads[a].load_state_dict(weights[-1][a])
            opt[a].load_state_dict(state['optim'][a])
            step=opt[a].state.get(heads[a].weight,{}).get('step',0)
            check(int(step)==(len(history)-1)*211,'Unexpected optimizer step')
        check(history[-1]['validation']==score(model,val,heads),'Resume scores changed')

    def record(epoch,loss,order):
        history.append(dict(epoch=epoch,updates=211*epoch,order=order,train_nll=loss,
                            validation=score(model,val,heads)))
        weights.append({a:{'weight':p.weight.detach().clone()} for a,p in heads.items()})
        b=io.BytesIO()
        torch.save(dict(binding=binding,weights=weights,history=history,
                        optim={a:o.state_dict() for a,o in opt.items()}),b)
        save(path,b.getvalue())
        save(out/'history.json',dump(history))
        print('epoch',epoch,'/30', {a:v['macro'] for a,v in history[-1]['validation'].items()},flush=True)

    if not history:
        record(0,None,None)
    else:
        print('Resuming from completed epoch',len(history)-1,flush=True)
    for epoch,order in enumerate(orders(len(tr['ids'])),1):
        digest=sha(order.numpy().tobytes())
        if epoch<len(history):
            check(digest==history[epoch]['order'],'Order changed')
            continue
        loss={a:0. for a in ARMS}
        for idx in order.split(512):
            for a,p in heads.items():
                opt[a].zero_grad(set_to_none=True)
                nll=F.nll_loss(forward(model,tr,a,p,idx),tr['y'][idx])
                check(torch.isfinite(nll),'Nonfinite loss')
                nll.backward()
                opt[a].step()
                loss[a]+=float(nll.detach())*len(idx)/len(order)
        check(all(int(opt[a].state[heads[a].weight]['step'])==epoch*211 for a in ARMS),'Budget')
        record(epoch,loss,digest)
    save(out/'history.json',dump(history))
    return history,weights


def compare(y,p,q,mask):
    good,before=p==y,q==y
    fixes=int((mask & good & ~before).sum())
    harms=int((mask & ~good & before).sum())
    return dict(n=int(mask.sum()),repairs=fixes,regressions=harms,net=fixes-harms,
                wrong_switch=int((mask & ~good & ~before & (p!=q)).sum()))


def results(model,val,history,weights):
    best={a:max(range(len(history)),key=lambda i:history[i]['validation'][a]['macro']) for a in ARMS}
    best['B0']=0
    z={'B0':predict(model,val,'B0',None)}
    for a in ARMS:
        p=projection()
        p.load_state_dict(weights[best[a]][a])
        z[a]=predict(model,val,a,p)
        m=~val['eligible']
        check(torch.equal(z[a][m],z['B0'][m]),'Fallback mismatch')
    y=val['y']
    pred={a:v.argmax(1) for a,v in z.items()}
    met={a:metrics(y,v) for a,v in z.items()}
    for a in ARMS:
        check(met[a]==history[best[a]]['validation'][a],'Checkpoint')
    masks=dict(full=torch.ones_like(y,dtype=torch.bool),paired=val['eligible'],
               fallback=~val['eligible'],active=val['B3'].norm(dim=1)>TOL)
    pairs={a+'-'+b:{k:compare(y,pred[a],pred[b],m) for k,m in masks.items()} for a,b in PAIRS}
    delta={a+'-'+b:100*(met[a]['macro']-met[b]['macro']) for a,b in PAIRS}
    drops={k:100*(met['B3']['f1'][k]-met['B0']['f1'][k]) for k in LABELS}
    gates=dict(matched=min(delta['B3-B1'],delta['B3-B2'])>=.05,
               baseline=delta['B3-B0']>0,classes=min(drops.values())>=-.2)
    same_epoch=[]
    for h in history:
        macro={a:m['macro'] for a,m in h['validation'].items()}
        macro['B0']=met['B0']['macro']
        same_epoch.append({a+'-'+b:100*(macro[a]-macro[b]) for a,b in PAIRS})
    stats=dict(best=best,metrics=met,last=history[-1]['validation'],delta_pp=delta,
               class_delta_pp=drops,paired=pairs,gates=gates,recommend_review=all(gates.values()),
               same_epoch_pp=same_epoch,test_reads=0)
    lines=['# DPTI seed42 validation screen','',
           '|Arm|Best epoch|Best Macro-F1 %|Last %|Web→Recon|Recon→Web|','|---|---|---|---|---|---|']
    for a in ALL:
        v=met[a]
        lines.append('|%s|%d|%.6f|%.6f|%d|%d|'%(a,best[a],100*v['macro'],
                     100*stats['last'].get(a,v)['macro'],*v['web_recon']))
    lines+=['','|Best vs best|Delta pp|Repairs|Regressions|Net|','|---|---|---|---|---|']
    for k,d in delta.items():
        r=pairs[k]['full']
        lines.append('|%s|%+.6f|%d|%d|%+d|'%(k,d,r['repairs'],r['regressions'],r['net']))
    lines+=['','|Class|B0 F1 %|B1 F1 %|B2 F1 %|B3 F1 %|B3 minus B0 pp|','|---|---|---|---|---|---|']
    for k in LABELS:
        lines.append('|'+k+'|'+''.join('%.6f|'%(100*met[a]['f1'][k]) for a in ALL)+'%+.6f|'%drops[k])
    lines+=['','Coverage by best-checkpoint comparison',
            '|Pair|Subset|N|Repairs|Regressions|Wrong to wrong|','|---|---|---|---|---|---|']
    for k,groups in pairs.items():
        for name,r in groups.items():
            lines.append(('|'+k+'|'+name+'|{n}|{repairs}|{regressions}|{wrong_switch}|').format(**r))
    lines+=['','Active means B3 vector norm above 1e-5. It does not trigger inference.',
            'Gates '+json.dumps(gates),'Recommend replication' if all(gates.values()) else 'Stop and retain Ordered',
            'Validation only. Different feature scales and support limit attribution. No test reads.']
    rows=(dict(sample_id=s,label=int(y[i]),pair=val['pair'][i],active=bool(masks['active'][i]),
               pred={a:int(pred[a][i]) for a in ALL},logp={a:z[a][i].tolist() for a in ALL})
          for i,s in enumerate(val['ids']))
    packed=gzip.compress(b''.join((json.dumps(r,separators=(',',':'))+'\n').encode() for r in rows),mtime=0)
    return {'summary.json':dump(stats),'report.md':('\n'.join(lines)+'\n').encode(),'selected.jsonl.gz':packed}
