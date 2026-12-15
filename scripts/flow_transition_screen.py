"""Matched Flow conditioning screen on the locked Ordered caches."""
import gzip
import io
import json
import torch
from torch.nn import functional as F

import flow_transition_preflight as pf
from flow_transition_preflight import ARMS, ConditionalTransitions, check, dump, snapshot, verify_frozen
from dpti_screen import LABELS, sha, save, orders, optimizer, metrics, compare

LOCK='55c165db6e0b83d16b18a8bb1a87bdedc8251079'
PF='0e84afab6c4ba05dd9db800120d14d15480ddf16'
OUT='flow_transition_screen_v1'
ALL=('F0',)+ARMS
PAIRS=[('F3',a) for a in ('F1','F2','F4')]+[(a,'F0') for a in ARMS]
FILES=['config.json','checks.json','history.json','summary.json','report.md',
       'selected.jsonl.gz','recovery.pt','status.json']


def config(rev):
    return dict(code=rev,protocol=LOCK,preflight=PF,seed=42,source_epoch=191,
                source=pf.screen.REV,split=pf.screen.SPLIT,classes=LABELS,inputs=pf.screen.HASHES,
                train_sha=pf.screen.TRAIN,epochs=30,batch=512,lr=1e-4,optimizer='Adam',
                torch=str(torch.__version__),parameters=3712,loss='mean NLL',arms=ALL,
                selection='earliest full validation macro maximum including epoch zero',
                gate_pp=dict(over_max_F1_F2=.05,above_F0=True,max_class_drop=.20),test_reads=0)


def load_inputs(repo):
    name='publication/github_audit.json'
    view=snapshot(repo,'origin',PF,pf.OUT,pf.FILES+[name])
    receipt=view.json(name)
    check(receipt['result_commit']=='4b818441ff69a8e9e56b042c6aaa563c797df6c9' and
          receipt['source_commit']=='0156fcfcfc270557251716b901b0454b7b9c13f8' and
          receipt['passed'] and receipt['recomputed'] and receipt['validation_ids']==13446 and
          receipt['model_updates']==receipt['test_reads']==0 and
          receipt['sha256']=={k:sha(view.data(k)) for k in pf.FILES},'Preflight receipt')
    audit=view.json('audit.json')
    rows=view.rows('validation.jsonl.gz')
    check(audit['passed'] and audit['frozen'] and audit['protocol']==pf.LOCK and
          audit['zero_matches']==dict.fromkeys(ALL,13446) and
          pf.summarize(rows)==view.json('summary.json'),'Preflight result')
    tr,v,models,digests,gold=pf.screen.load_inputs(repo)
    for split,d in [('train',tr),('val',v)]:
        n=d['features']['lengths']
        j=pf.donors(d['ids'],n)
        check(pf.coverage(n,j)==audit['checks'][split],split+' donor drift')
        d['donor']=j
    for i,r in enumerate(rows):
        check((v['ids'][i],int(v['labels'][i]),int(v['features']['lengths'][i]),gold[i]['reference'],
               v['ids'][int(v['donor'][i])])==(r['sample_id'],r['label'],r['steps'],r['pred'],r['donor_id'])
              and (gold[i]['sample_id'],gold[i]['label'])==(r['sample_id'],r['label']),'Validation ID drift')
    return tr,v,models,digests,gold


@torch.no_grad()
def prepare(cache,model,gold=None):
    f=cache['features']
    n=f['lengths']
    x=f['transitions']
    pf.layout(x,n)
    offsets=n.cumsum(0)-n
    base=[]
    for i in range(0,len(n),16 if gold else 512):
        sl=slice(i,i+(16 if gold else 512))
        start=int(offsets[i])
        z=model.readout(f['packet_mean'][sl],x[start:start+int(n[sl].sum())],n[sl])[0]
        base.append(f['packet'][sl]+z)
    d=dict(ids=cache['ids'],y=torch.as_tensor(cache['labels'],dtype=torch.long),n=n,x=x,
           offsets=offsets,base=torch.cat(base),flow=f['flow'],mean=f['packet_mean'],donor=cache['donor'])
    if gold:
        d['ref']=torch.tensor([r['reference'] for r in gold])
        d['scores']=torch.tensor([r['logp']['B0'] for r in gold])
    else:
        with torch.enable_grad():
            d['probe']=pf.probe(model,ConditionalTransitions(),cache,d['donor'])
    return d


def forward(model,d,arm,p,idx):
    flow=d['flow'][idx]
    base=d['base'][idx]
    if arm!='F0':
        n=d['n'][idx]
        start=d['offsets'][idx]-(n.cumsum(0)-n)
        rows=torch.arange(int(n.sum()))+torch.repeat_interleave(start,n)
        base=base+p(d['x'][rows],n,flow,d['mean'][idx],d['flow'][d['donor'][idx]],arm)
    return model.fusion(flow,base)[0]


@torch.no_grad()
def predict(model,val,a,p):
    chunks=[]
    for idx in torch.arange(len(val['ids'])).split(512):
        chunks.append(forward(model,val,a,p,idx))
    z=torch.cat(chunks)
    check(torch.isfinite(z).all(),'Invalid scores')
    return z


def precheck(model,tr,val):
    z=predict(model,val,'F0',None)
    check(torch.equal(z.argmax(1),val['ref']) and
          torch.allclose(z,val['scores'],atol=2e-4,rtol=2e-5),'Baseline drift')
    init=ConditionalTransitions()
    check(sum(p.numel() for p in init.parameters())==3712,'Parameter count')
    for a in ARMS:
        check(torch.equal(z,predict(model,val,a,init)),'Zero drift')
    return dict(passed=True,zero_matches=len(z),baseline=metrics(val['y'],z),
                max_error=float((z-val['scores']).abs().max()),probe=tr['probe'],
                synthetic=pf.synthetic(),test_reads=0,model_updates=0)


def score(model,val,heads):
    return {a:metrics(val['y'],predict(model,val,a,p)) for a,p in heads.items()}



def run_epochs(model,tr,val,out,binding):
    heads={a:ConditionalTransitions() for a in ARMS}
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
            step=opt[a].state.get(heads[a].out.weight,{}).get('step',0)
            check(int(step)==(len(history)-1)*211,'Unexpected optimizer step')
        check(history[-1]['validation']==score(model,val,heads),'Resume scores changed')

    def record(epoch,loss,order):
        history.append(dict(epoch=epoch,updates=211*epoch,order=order,train_nll=loss,
                            validation=score(model,val,heads)))
        weights.append({a:{k:v.detach().clone() for k,v in p.state_dict().items()} for a,p in heads.items()})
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
        check(all(int(opt[a].state[heads[a].out.weight]['step'])==epoch*211 for a in ARMS),'Budget')
        record(epoch,loss,digest)
    save(out/'history.json',dump(history))
    return history,weights


def results(model,val,history,weights):
    best={a:max(range(len(history)),key=lambda i:history[i]['validation'][a]['macro']) for a in ARMS}
    best['F0']=0
    z={'F0':predict(model,val,'F0',None)}
    for a in ARMS:
        p=ConditionalTransitions()
        p.load_state_dict(weights[best[a]][a])
        z[a]=predict(model,val,a,p)
        m=val['n']==0
        check(torch.equal(z[a][m],z['F0'][m]),'Fallback mismatch')
    y=val['y']
    pred={a:v.argmax(1) for a,v in z.items()}
    met={a:metrics(y,v) for a,v in z.items()}
    for a in ARMS:
        check(met[a]==history[best[a]]['validation'][a],'Checkpoint')
    n=val['n']
    masks=dict(full=n>=0,none=n==0,single=n==1,multi=n>1)
    fixed=ConditionalTransitions()
    fixed.load_state_dict(weights[best['F3']]['F3'])
    controls={}
    for a in ('F2','F4'):
        alt=predict(model,val,a,fixed)
        diff=(z['F3']-alt).abs().amax(1)
        if a=='F2':
            check(float(diff[n<=1].max())<=pf.TOL,'Single-window identity')
        controls[a]=dict(metrics=metrics(y,alt),segments={
            k:dict(max_score_gap=float(diff[m].max()),**compare(y,pred['F3'],alt.argmax(1),m))
            for k,m in masks.items()})
    pairs={a+'-'+b:{k:compare(y,pred[a],pred[b],m) for k,m in masks.items()} for a,b in PAIRS}
    delta={a+'-'+b:100*(met[a]['macro']-met[b]['macro']) for a,b in PAIRS}
    drops={k:100*(met['F3']['f1'][k]-met['F0']['f1'][k]) for k in LABELS}
    gates=dict(matched=min(delta['F3-F1'],delta['F3-F2'])>=.05,
               baseline=delta['F3-F0']>0,classes=min(drops.values())>=-.2)
    same_epoch=[]
    for h in history:
        macro={a:m['macro'] for a,m in h['validation'].items()}
        macro['F0']=met['F0']['macro']
        same_epoch.append({a+'-'+b:100*(macro[a]-macro[b]) for a,b in PAIRS})
    stats=dict(fixed_F3_vs=controls,beats_mismatch=delta['F3-F4']>0,best=best,metrics=met,last=history[-1]['validation'],delta_pp=delta,
               class_delta_pp=drops,paired=pairs,gates=gates,recommend_review=all(gates.values()),
               same_epoch_pp=same_epoch,test_reads=0)
    lines=['# Flow-conditioned transitions seed42 validation screen','',
           '|Arm|Best epoch|Best Macro-F1 %|Last %|Web to Recon|Recon to Web|','|---|---|---|---|---|---|']
    for a in ALL:
        v=met[a]
        lines.append('|%s|%d|%.6f|%.6f|%d|%d|'%(a,best[a],100*v['macro'],
                     100*stats['last'].get(a,v)['macro'],*v['web_recon']))
    lines+=['','|Best vs best|Delta pp|Repairs|Regressions|Net|','|---|---|---|---|---|']
    for k,d in delta.items():
        r=pairs[k]['full']
        lines.append('|%s|%+.6f|%d|%d|%+d|'%(k,d,r['repairs'],r['regressions'],r['net']))
    lines+=['','|Class|F0 F1 %|F1 F1 %|F2 F1 %|F3 F1 %|F4 F1 %|F3 minus F0 pp|','|---|---|---|---|---|---|---|']
    for k in LABELS:
        lines.append('|'+k+'|'+''.join('%.6f|'%(100*met[a]['f1'][k]) for a in ALL)+'%+.6f|'%drops[k])
    lines+=['','Coverage by best-checkpoint comparison',
            '|Pair|Subset|N|Repairs|Regressions|Wrong to wrong|','|---|---|---|---|---|---|']
    for k,groups in pairs.items():
        for name,r in groups.items():
            lines.append(('|'+k+'|'+name+'|{n}|{repairs}|{regressions}|{wrong_switch}|').format(**r))
    lines+=['','Single-window placement is identical at shared weights. See fixed_F3_vs in summary.json.',
            'Gates '+json.dumps(gates),'Recommend replication' if all(gates.values()) else 'Stop and retain Ordered',
            'Validation only. F4 tests alignment only. Without beating F4, same-flow specificity is unsupported. No test reads.']
    rows=(dict(sample_id=s,label=int(y[i]),steps=int(n[i]),donor_id=val['ids'][int(val['donor'][i])],
               pred={a:int(pred[a][i]) for a in ALL},logp={a:z[a][i].tolist() for a in ALL})
          for i,s in enumerate(val['ids']))
    packed=gzip.compress(b''.join((json.dumps(r,separators=(',',':'))+'\n').encode() for r in rows),mtime=0)
    return {'summary.json':dump(stats),'report.md':('\n'.join(lines)+'\n').encode(),'selected.jsonl.gz':packed}
