"""Pinned training-only replay and U0–U6 diagnostic exports."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import LABELS, check, dump, snapshot
import short_payload_preflight as T
import evidence_availability_stats as stats
from xgnid import evidence_availability as u

OUT = 'evidence_availability_preflight_v1'
LOCK = 'b1b54cd78aaa73c42a43c8cac70c131f7bf6bdf8'
BASE = 'e602e519d1ee105e27a725dfc3f4dab1b0243dbb'
REF = '69b33a0e6f62558087c1e8e2066cf230d48f40a9'
RECEIPT_SHA = '82402422de21c3c47f4a369d4bf48416e7be2a10e202e1e5bb0cff5ba6ad019a'
FILES, RECEIPT, CACHE = T.FILES, T.RECEIPT, T.CACHE
EXPECTED = [[2388,133,21],[2808,0,28]]
PRIOR = 292798


def configuration(rev):
    cfg = T.configuration(BASE)
    return dict(source_commit=rev, protocol=LOCK, prior_source=BASE, prior_results=REF,
                prior_receipt_sha256=RECEIPT_SHA, sources=cfg['sources'], seed=42,
                training_splits=cfg['training_splits'], column_sha256=cfg['column_sha256'],
                clean=cfg['clean'], content=cfg['content'], arms=list(u.ARMS),
                shared='n, protocol, directions, nonempty flags, direction availability and fraction',
                increments=stats.PAIRS, swap_blocks=stats.BLOCKS, repeats=u.REPEATS,
                rotations=T.stats.DRAWS, bootstrap=stats.BOOT, ridge=u.b.RIDGE, numpy=np.__version__,
                condition='centered nonempty fraction times 33 non-protocol Flow features',
                targets={k:list(v) for k,v in u.TARGETS.items()}, forecasts=['mean','D','context'],
                fold='sha256(42|U6|group_id)[:16] mod 5 within B',
                metric='sum of squared one-hot errors per row, lower is better',
                matched='mean other-group J loss in identical F/L minus receiver J loss',
                historical=EXPECTED, train_only=True, formal_training=False, automatic_training=False)


def previous(repo):
    view = snapshot(repo,'origin',REF,T.OUT,FILES+[RECEIPT])
    check(sha(view.data(RECEIPT))==RECEIPT_SHA, 'T receipt mismatch')
    seal, cfg, a, s = (view.json(k) for k in (RECEIPT,'config.json','audit.json','summary.json'))
    expected = T.configuration(BASE)
    expected['sources']['torch'] = cfg['sources']['torch']
    expected['numpy'] = cfg['numpy']
    cache = json.loads(CACHE.read_bytes())
    check(cfg==expected and seal['source_commit']==a['source_commit']==BASE
          and seal['protocol']==a['protocol']==T.LOCK and seal['prior_results']==T.REF
          and seal['passed'] and seal['recomputed'] and seal['passes']==2
          and seal['sha256']=={k:sha(view.data(k)) for k in FILES}
          and a['files']=={k:sha(view.data(k)) for k in FILES if k!='audit.json'}
          and a['prior_receipt_sha256']==T.RECEIPT_SHA and a['passed'] and a['prior_verified']
          and a['prior_predictions_checked']==PRIOR and s['class_order']==LABELS
          and s['splits']==cache['splits'] and a['train_graph_reads']==cache['train_rows']
          and a['train_edges']==cache['train_edges'] and a['flow_sha256']==cache['flow_sha256_expected']
          and a['metadata_sha256']==cache['metadata_sha256'] and a['group_overlap']==a['ordered_forward_calls']==0
          and all(not d[k] for d in (a,seal) for k in ('automatic_training','model_updates',
                   'test_reads','validation_reads','formal_predictions_changed')), 'T binding drift')
    rows = T.unpack(view.data('held_train.jsonl.gz'))
    check(T.S.R.c_hash(rows)==a['c_sha256']==cache['c_sha256']
          and T.S.stats.binding(rows)==s['splits']['C']['ids_sha'], 'T ID drift')
    T.S.stats.validate(rows)
    T.stats.original(rows)
    return rows, s


def check_scores(current, archived):
    count, delta = 0, 0.
    check(len(current)==len(archived), 'T size')
    for x,y in zip(current,archived):
        for key in ('sample_id','group_id','label','windows','scope','keys','file','present','seen',
                    'shared_hist','shared_prefix','template_seen','exchange','donor','x','ref'):
            check(x.get(key)==y.get(key), 'T identity or availability drift '+key)
        if not x['windows']:
            check('scores' not in x and 'scores' not in y, 'Unexpected T zero scores')
            continue
        left, right = x['alternatives'], y['alternatives']
        check(set(left)==set(right) and set(x['scores'])==set(y['scores'])=={'S1','S2',*T.t.ARMS},
              'T alternative coverage')
        pairs = [(x['scores'][k],y['scores'][k]) for k in x['scores']]
        for code in left:
            check(left[code]['changes']==right[code]['changes'], 'T intervention drift')
            pairs.extend((left[code][k],right[code][k]) for k in ('extra','interaction'))
        v,w = (np.asarray(a) for a in zip(*pairs))
        check(v.shape==w.shape==(len(pairs),8) and np.array_equal(v.argmax(1),w.argmax(1))
              and np.max(np.abs(v-w))<=T.t.EPS, 'T scores drift')
        count += len(pairs)
        delta = max(delta,float(np.max(np.abs(v-w))))
    history = []
    for present in (True,False):
        part = [x for x in current if x['windows']==1 and any(x['present'])==present]
        y = np.array([x['label'] for x in part])
        a,b = (np.array([np.argmax(x['scores'][k]) for x in part])==y for k in ('S1','S2'))
        history.append([len(y),int((b & ~a).sum()),int((a & ~b).sum())])
    check(history==EXPECTED, 'T observed or empty drift '+str(history))
    return dict(decisions=count,max_abs_error=delta,single=history)


def identifiers(repo, folds, labels, current):
    # Reload only the slim training group table, never the graphs or any other partition.
    prior = T.S.R.N.first
    view = snapshot(repo,'origin',prior.inp.GROUPS,'flow_hard_packet_v1_preflight',[prior.GROUPS])
    check(view.verified[prior.GROUPS]['sha256']==prior.inp.SHA[prior.GROUPS], 'Group table drift')
    rows = [{k:r[k] for k in ('sample_id','group_id','label')} for r in view.rows(prior.GROUPS)]
    check(len(rows)==len(folds)==len({r['sample_id'] for r in rows}) and
          [u.b.fold(r['group_id']) for r in rows]==folds.tolist(), 'Group isolation failed')
    b,c = ([rows[j] for j in torch.where(folds==k)[0].tolist()] for k in (3,4))
    check([v['label'] for v in b]==labels.tolist() and len(c)==len(current) and
          all(all(v[k]==r[k] for k in v) for v,r in zip(c,current)), 'Training membership mismatch')
    return rows


def replay(repo):
    prior, meta = previous(repo)
    old, summary = T.previous(repo)
    check(meta['coverage']==summary['coverage'] and meta['packets']==summary['packets'], 'S/T lineage')
    print('U0 locked S and T archives verified. Checking train only.',flush=True)
    current,box,flow,n,folds,labels,checks = T.replay(repo,old,summary)
    del old
    check(checks['predictions']==PRIOR, 'S replay population')
    for r,flags in zip(current,box.novelty(folds)):
        r.update(flags)
    T.t.contexts(flow,box,n,folds,labels,current)
    history = check_scores(current,prior)
    print('U0 replay passed',history,flush=True)
    ids = identifiers(repo,folds,labels,current)
    return current, box, flow, n, folds, labels, ids, dict(S=checks,T=history)


def condition(table, x, q, rows, labels, scores, specs):
    """Matched width null on independent B/C draws. Do not pass C labels to this function."""
    n = len(labels)
    target = torch.nn.functional.one_hot(labels,8).double()
    signal, have = u.q_signal(q, [r['slot'] for r in rows], n)
    specs['Mod'] = {}
    mod, slope = u.modulate(table['J'],x,q,signal,target,scores['DFL'],specs['Mod'])
    scores['Mod'] = mod
    donors, details = [], {}
    for tag, part, s in [('B',rows[:n],signal[:n]),('C',rows[n:],signal[n:])]:
        moves, match = stats.moves(part, 'U5-'+tag, ('slot',), np.array([r['filled']>0 for r in part]),
                                  u.REPEATS)
        donors.append(torch.from_numpy(moves))
        details[tag] = dict(matched=int(match.sum()),changed=(s[donors[-1]]!=s).sum(1).tolist())
    record = []
    spec_ranks = []
    for i in range(u.REPEATS):
        alt = torch.cat((signal[:n][donors[0][i]],signal[n:][donors[1][i]]))
        spec = {}
        other = u.modulate(table['J'],x,q,alt,target,scores['DFL'],spec)[0]
        check(spec['width']==specs['Mod']['width'], 'U5 matched width drift')
        spec_ranks.append(spec['rank'])
        if i==0:
            # The fixed-coefficient change is affine in the one switched signal.
            c_only = torch.cat((signal[:n],alt[n:]))
            direct = u.modulate(table['J'],x,q,c_only,target,scores['DFL'])[0]
            fast = mod+(alt[n:]-signal[n:])[:,None]*slope
            check(torch.allclose(direct,fast,atol=1e-9,rtol=0), 'Fixed signal reconstruction failed')
        record.append(other)
    details['refit_ranks'] = spec_ranks
    trace = [dict(active=active,signal=v,slope=m) for active,v,m in
             zip(have[n:].tolist(),signal[n:].tolist(),slope.tolist())]
    return trace, torch.stack(record,1), details


def analyze(current, box, flow, n, folds, labels, ids):
    coverage = stats.coverage([r['label'] for r in ids],n.numpy(),box.present,folds.numpy())
    table, x, q, keys = u.designs(flow,box,n,folds)
    nb = len(labels)
    items = [dict(sample_id=ids[i]['sample_id'],group_id=ids[i]['group_id'])
             for k in (3,4) for i in torch.where(folds==k)[0].tolist()]
    for j,r in enumerate(items):
        r.update({k:values[j] for k,values in keys.items()})
    print('U1-U5 pooled readouts, structural controls and fixed/modulated availability.',flush=True)
    scores,specs = u.classify(table,labels,q)
    trace,refits,permutations = condition(table,x,q,items,labels,scores,specs)
    print('U6 B-only five-fold utility estimates and held diagnostic predictions.',flush=True)
    estimates, oof = u.forecast(table,labels,items[:nb],(q[:nb]>0).numpy())
    y = torch.tensor([v['label'] for v in current])
    refit_loss = (refits-torch.nn.functional.one_hot(y,8).double()[:,None,:]).square().sum(2)
    alt, risk = refits.argmax(2).tolist(), refit_loss.tolist()
    arms = {k:z.tolist() for k,z in scores.items()}
    retained = ('windows','label','scope','file','present','seen','shared_hist','shared_prefix','template_seen')
    records = items[nb:]
    check(len(records)==len(current)==len(trace), 'Held coverage')
    identities = {}
    for i,(row,r) in enumerate(zip(records,current)):
        check((row['sample_id'],row['group_id'])==(r['sample_id'],r['group_id']), 'C rows drift')
        for key,code in [('joint',(row['d'],row['x'],row['y'])),('content',row['p'])]:
            previous = r['keys'][key]
            check(identities.setdefault((key,'T',previous),code)==code and
                  identities.setdefault((key,'U',code),previous)==previous, 'T stratum drift '+key)
        row.update({k:r[k] for k in retained})
        row.update(trace[i], scores={k:v[i] for k,v in arms.items()}, random_pred=alt[i],random_loss=risk[i],
                   forecasts={k:None if v is None else v[i] for k,v in estimates.items()})
    return records,dict(coverage=coverage, specs=specs, permutations=permutations, oof=oof)


def compute(repo,rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    *inputs, history = replay(repo)
    rows,design = analyze(*inputs)
    del inputs
    cache = json.loads(CACHE.read_bytes())
    check(T.S.R.c_hash(rows)==cache['c_sha256'], 'Held binding')
    print('U4-U6 recounting held train decisions, support and uncertainty.',flush=True)
    summary = dict(splits=cache['splits'],class_order=LABELS,replay=history,design=design,
                   results=stats.summarize(rows,design))
    files = {'config.json':dump(configuration(rev)), 'held_train.jsonl.gz':pack(rows),
             'summary.json':dump(summary), 'report.md':stats.report(summary).encode()}
    files['audit.json'] = dump(dict(source_commit=rev, protocol=LOCK, prior_receipt_sha256=RECEIPT_SHA,
        passed=True, prior_verified=True, historical_decisions=history['T']['decisions'],
        train_graph_reads=cache['train_rows'], train_edges=cache['train_edges'], group_overlap=0,
        flow_sha256=cache['flow_sha256_expected'],metadata_sha256=cache['metadata_sha256'],
        c_sha256=T.S.R.c_hash(rows), classification_probes=len(design['specs']),
        refit_controls=u.REPEATS, paired_rotations=T.stats.DRAWS, bootstrap=stats.BOOT,
        inner_group_folds=u.FOLDS,ordered_forward_calls=0,model_updates=0,formal_predictions_changed=0,
        validation_reads=0,test_reads=0,automatic_training=False,
        files={k:sha(v) for k,v in files.items()}))
    return files


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo',type=Path)
    parser.add_argument('rev')
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    content = compute(args.repo,args.rev)
    args.out.mkdir()
    for filename,payload in content.items():
        (args.out/filename).write_bytes(payload)
