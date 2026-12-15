"""G1-G4 matched train batches, four-cell objectives and deterministic epoch recovery."""
import io
import json
import torch
from torch.nn import functional as F

from conditional_pair_checks import gather
import conditional_pair_screen_inputs as sources
from conditional_pair_inputs import sha, REV, SPLIT, SHA
from conditional_pair_preflight import pack
from dpti_screen import (check, dump, compare, metrics, save, snapshot, verify_frozen,
                         LABELS, PF, HASHES, FILES)
from xgnid.conditional_pair import ARMS as ALL, Correction, TAU, auxiliary, four_scores, mixed

LOCK = '9163901e7ae71ac686732fb97f0dd88cbf9a5fa3'
OUT = 'conditional_pair_screen_v1'
ARMS = ALL[1:]
PAIRS = [('G3', a) for a in ('G1', 'G2', 'G4')] + [(a, 'G0') for a in ARMS]
COEFF = .1
EPOCHS = 30


def config(rev):
    return dict(source_commit=rev, protocol=LOCK, preflight=sources.PREFLIGHT,
                pairs_sha256=sources.PAIRS_SHA, seed=42, pair_seed=4242, ordered_epoch=191,
                source=REV, split=SPLIT, classes=LABELS, inputs=SHA, validation_reference=PF,
                validation_sha256=HASHES['frozen_val_features.pt'], arms=ALL,
                parameters=3200, epochs=EPOCHS, batch=512, pairs_per_epoch=42923, lr=1e-4,
                optimizer='Adam', betas=[.9,.999], eps=1e-8, weight_decay=0,
                torch=str(torch.__version__), device='cpu', threads=1, loss='mean NLL',
                auxiliary_weight=COEFF, temperature=TAU,
                auxiliary={'G2':'symmetric binary','G3':'true mixed','G4':'fixed balanced signs'},
                selection='earliest max full validation Macro-F1 incl 0',
                gate_pp=dict(strictly_above=['G0','G1','G2','G4'], max_class_drop=.20), test_reads=0)


def forward(model, f, head, idx, cross=True):
    packet = f['base'][idx]
    if head is not None:
        args = gather(f, idx)
        if cross:
            correction = head(*args)
        else:
            def additive(module):
                return module.message(*module.encode(*args), cross=False)
            diff = additive(head.live)-additive(head.initial)
            correction = torch.where((args[-1]>0)[:,None], diff, torch.zeros_like(diff))
        packet = packet + correction
    return model.fusion(f['flow'][idx], packet)[0]


def pair_loss(tr, arm, head, ix):
    i, j = tr['pairs'][ix].T
    y = tr['y'][i]
    check(torch.equal(y, tr['y'][j]), 'Cross-class pair')
    u, v = head.live.encode(*gather(tr, torch.cat((i, j))))
    scores = four_scores(head.live, u, v, tr['q'][y])
    signs = tr['signs'][ix] if arm == 'G4' else None
    return auxiliary(arm, scores, signs), mixed(scores).detach()


@torch.no_grad()
def predict(model, val, head, cross=True):
    z = torch.cat([forward(model, val, head, i, cross) for i in torch.arange(len(val['y'])).split(512)])
    check(torch.isfinite(z).all(), 'Invalid validation score')
    return z


def measure(y, z):
    m = metrics(y, z)
    m['benign_spoofing'] = [m['confusion'][0][2], m['confusion'][2][0]]
    return m


def score(model, val, heads):
    return {a: measure(val['y'], predict(model, val, p)) for a,p in heads.items()}


def schedule(n, pairs):
    data = torch.Generator().manual_seed(42)
    plan = torch.Generator().manual_seed(4242)
    for epoch in range(1, EPOCHS+1):
        order = torch.randperm(n, generator=data)
        aux = torch.randperm(pairs, generator=plan)
        yield epoch, order, aux, [sha(x.numpy().tobytes()) for x in (order, aux)]


def optimizer(head):
    return torch.optim.Adam(head.live.parameters(), lr=1e-4)


def check_state(head, opt, steps):
    ref = Correction().initial
    check(all(torch.equal(p, r) and p.grad is None and not p.requires_grad
              for p,r in zip(head.initial.parameters(), ref.parameters())), 'Initial copy changed')
    for p in head.live.parameters():
        check(torch.isfinite(p).all() and int(opt.state.get(p,{}).get('step',0)) == steps, 'Invalid Adam step')


def train_epoch(model, tr, heads, opt, order, aux):
    batches = order.split(512)
    check(len(aux) >= len(batches), 'Insufficient matched pairs')
    totals = {a:dict(nll=0., auxiliary=None if a=='G1' else 0.,
                     mean_true_gap=None if a=='G1' else 0.) for a in heads}
    for idx, ix in zip(batches, torch.tensor_split(aux, len(batches))):
        for arm, head in heads.items():
            opt[arm].zero_grad(set_to_none=True)
            loss = F.nll_loss(forward(model, tr, head, idx), tr['y'][idx])
            totals[arm]['nll'] += float(loss.detach())*len(idx)/len(order)
            if arm != 'G1':
                term, gap = pair_loss(tr, arm, head, ix)
                totals[arm]['auxiliary'] += float(term.detach())*len(ix)/len(aux)
                totals[arm]['mean_true_gap'] += float(gap.sum())/len(aux)
                loss = loss + COEFF*term
            check(torch.isfinite(loss), 'Nonfinite loss')
            loss.backward()
            check(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.live.parameters()),
                  'Nonfinite or disconnected gradient')
            opt[arm].step()
    return totals


def run_epochs(model, tr, val, out, binding):
    heads = {a:Correction() for a in ARMS}
    opt = {a:optimizer(p) for a,p in heads.items()}
    n, count = len(tr['y']), len(tr['pairs'])
    steps = (n+511)//512
    path = out/'recovery.pt'
    history, weights = [], []
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        check(state['binding'] == binding, 'Resume binding')
        weights, history = state['weights'], state['history']
        check(1 <= len(history) == len(weights) <= EPOCHS+1, 'Resume length')
        for a in ARMS:
            heads[a].load_state_dict(weights[-1][a])
            opt[a].load_state_dict(state['optim'][a])
            check_state(heads[a], opt[a], (len(history)-1)*steps)
        check(history[-1]['validation'] == score(model, val, heads), 'Resume scores changed')
        torch.set_rng_state(state['rng'])
        print('Resuming from completed epoch', len(history)-1, flush=True)

    def record(epoch, losses, digests):
        for a in ARMS:
            check_state(heads[a], opt[a], epoch*steps)
        history.append(dict(epoch=epoch, updates=steps*epoch, order=digests, train=losses,
                            train_examples=n if epoch else 0, pairs_per_aux_arm=count if epoch else 0,
                            validation=score(model,val,heads)))
        weights.append({a:{k:v.detach().clone() for k,v in p.state_dict().items()} for a,p in heads.items()})
        buf = io.BytesIO()
        torch.save(dict(binding=binding, weights=weights, history=history, rng=torch.get_rng_state(),
                        optim={a:o.state_dict() for a,o in opt.items()}), buf)
        save(path, buf.getvalue())
        save(out/'history.json', dump(history))
        print('epoch', epoch, '/', EPOCHS, {a:v['macro'] for a,v in history[-1]['validation'].items()}, flush=True)

    if not history:
        record(0, None, None)
    for epoch, order, aux, digests in schedule(n, count):
        if epoch < len(history):
            check(history[epoch]['order'] == digests and history[epoch]['updates'] == epoch*steps, 'Resume schedule')
            continue
        record(epoch, train_epoch(model,tr,heads,opt,order,aux), digests)
    save(out/'history.json', dump(history))
    return history, weights


def decision(delta, drops):
    return dict(baseline=delta['G3-G0']>0, classification=delta['G3-G1']>0,
                ordinary=delta['G3-G2']>0, orientation=delta['G3-G4']>0, classes=min(drops.values())>=-.2)


def results(model,val,history,weights):
    best={a:max(range(len(history)),key=lambda i:history[i]['validation'][a]['macro']) for a in ARMS}
    best['G0']=0
    z={'G0':predict(model,val,None)}
    for a in ARMS:
        p=Correction()
        p.load_state_dict(weights[best[a]][a])
        z[a]=predict(model,val,p)
        m=val['lengths']==0
        check(torch.equal(z[a][m],z['G0'][m]),'Fallback mismatch')
    y=val['y']
    pred={a:v.argmax(1) for a,v in z.items()}
    met={a:measure(y,v) for a,v in z.items()}
    for a in ARMS:
        check(met[a]==history[best[a]]['validation'][a],'Checkpoint')
    n=val['lengths']
    masks=dict(full=n>=0,none=n==0,single=n==1,multi=n>1)
    fixed=Correction()
    fixed.load_state_dict(weights[best['G3']]['G3'])
    alt=predict(model,val,fixed,cross=False)
    controls=dict(metrics=measure(y,alt),max_score_gap=float((z['G3']-alt).abs().max()),
                  enabled_vs_disabled=compare(y,pred['G3'],alt.argmax(1),masks['full']))
    pairs={a+'-'+b:{k:compare(y,pred[a],pred[b],m) for k,m in masks.items()} for a,b in PAIRS}
    delta={a+'-'+b:100*(met[a]['macro']-met[b]['macro']) for a,b in PAIRS}
    drops={k:100*(met['G3']['f1'][k]-met['G0']['f1'][k]) for k in LABELS}
    gates=decision(delta,drops)
    same_epoch=[]
    for h in history:
        macro={a:m['macro'] for a,m in h['validation'].items()}
        macro['G0']=met['G0']['macro']
        same_epoch.append({a+'-'+b:100*(macro[a]-macro[b]) for a,b in PAIRS})
    stats=dict(G3_without_product=controls,best=best,metrics=met,last=history[-1]['validation'],delta_pp=delta,
               class_delta_pp=drops,paired=pairs,gates=gates,recommend_review=all(gates.values()),
               same_epoch_pp=same_epoch,test_reads=0)
    lines=['# Class-conditional counterfactual pairing seed42 validation screen','',
           '|Arm|Best epoch|Best Macro-F1 %|Last %|Web to Recon|Recon to Web|Benign to Spoofing|Spoofing to Benign|','|---|---|---|---|---|---|---|---|']
    for a in ALL:
        v=met[a]
        lines.append('|%s|%d|%.6f|%.6f|%d|%d|%d|%d|'%(a,best[a],100*v['macro'],
                     100*stats['last'].get(a,v)['macro'],*v['web_recon'],*v['benign_spoofing']))
    lines+=['','|Best vs best|Delta pp|Repairs|Regressions|Net|','|---|---|---|---|---|']
    for k,d in delta.items():
        r=pairs[k]['full']
        lines.append('|%s|%+.6f|%d|%d|%+d|'%(k,d,r['repairs'],r['regressions'],r['net']))
    lines+=['','|Class|G0 F1 %|G1 F1 %|G2 F1 %|G3 F1 %|G4 F1 %|G3 minus G0 pp|','|---|---|---|---|---|---|---|']
    for k in LABELS:
        lines.append('|'+k+'|'+''.join('%.6f|'%(100*met[a]['f1'][k]) for a in ALL)+'%+.6f|'%drops[k])
    lines+=['','Coverage by best-checkpoint comparison',
            '|Pair|Subset|N|Repairs|Regressions|Wrong to wrong|','|---|---|---|---|---|---|']
    for k,groups in pairs.items():
        for name,r in groups.items():
            lines.append(('|'+k+'|'+name+'|{n}|{repairs}|{regressions}|{wrong_switch}|').format(**r))
    lines+=['','G0 Ordered. G1 NLL. G2 ordinary contrast. G3 mixed gap. G4 balanced orientation.',
            'G3 with the product removed at fixed best weights: %.6f%% Macro-F1.'%(100*controls['metrics']['macro']),
            'The removal is diagnostic only. The graph encoders remained frozen.',
            'Gates '+json.dumps(gates),'Recommend replication' if all(gates.values()) else 'Stop and retain Ordered',
            'Single seed validation only. No test reads or automatic follow-up.']
    rows=(dict(sample_id=s,label=int(y[i]),steps=int(n[i]),
               pred={a:int(pred[a][i]) for a in ALL},logp={a:z[a][i].tolist() for a in ALL})
          for i,s in enumerate(val['ids']))
    packed=pack(rows)
    return {'summary.json':dump(stats),'report.md':('\n'.join(lines)+'\n').encode(),'selected.jsonl.gz':packed}
