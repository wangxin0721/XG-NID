"""Reproduce U on pinned training inputs, then diagnose V without any model update."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import evidence_availability_preflight as U
from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import LABELS, check, dump, snapshot
from xgnid import within_structure as v
import within_structure_stats as stats

OUT = 'within_structure_utility_v1'
LOCK = v.LOCK
BASE = 'c58a32ce2789abe93ba6ee79d313925914e2b17d'
REF = '52219876adb04b41d60b758a7a231bd39ba2c280'
RECEIPT_SHA = '875cbf4bffa03aa58be5f5b334e29940cfa4f59882b130586054157ad94c6e5d'
RECEIPT, FILES, CACHE = U.RECEIPT, U.FILES, U.CACHE
EXPECTED = (9533, 9122, 379, 5200, 3922, 81)
TOL = 1e-9


def configuration(rev):
    prior = U.configuration(BASE)
    return dict(source_commit=rev, protocol=LOCK, prior_source=BASE, prior_results=REF,
                prior_receipt_sha256=RECEIPT_SHA, seed=42, numpy=np.__version__,
                sources=prior['sources'], training_splits=prior['training_splits'],
                clean=prior['clean'], column_sha256=prior['column_sha256'], content=prior['content'],
                split=prior['fold'], isolation='SHA256(42|V5|d|x|y)[:16] mod 5, exclude shard in B',
                arms=list(v.HEADS), direct=list(v.DIRECT), projection_width=v.WIDTH,
                projection='PCG64(42) normal / sqrt(width), tanh, P1 P2 residual_X L',
                targets=['a = DFL loss - J loss','m = matched donor loss - J loss'],
                fit='equal mass per fold and structure cell plus within-cell centered loss',
                ridge=v.u.b.RIDGE, epsilon=v.EPS, replay_tolerance=TOL, bootstrap=stats.BOOT,
                train_only=True, formal_training=False, automatic_training=False)


def compare(a, b, reason):
    # Use equality for IDs, integer counts, decisions and discrete fields.
    if a == b and type(a) is type(b):
        return
    if isinstance(a, dict) and isinstance(b, dict):
        check(a.keys()==b.keys(),reason)
        for k,x in a.items():
            compare(x,b[k],reason+'/'+k)
    elif isinstance(a,list) and isinstance(b,list):
        check(len(a)==len(b),reason)
        for i,(x,y) in enumerate(zip(a,b)):
            compare(x,y,reason+'/'+str(i))
    else:
        check(type(a) is float and type(b) is float and abs(a-b)<=TOL,reason)


def previous(repo):
    view = snapshot(repo,'origin',REF,U.OUT,FILES+[RECEIPT])
    check(sha(view.data(RECEIPT))==RECEIPT_SHA,'U receipt SHA mismatch')
    seal,conf,a,s = (view.json(k) for k in (RECEIPT,'config.json','audit.json','summary.json'))
    cache = json.loads(CACHE.read_bytes())
    expected = U.configuration(BASE)
    expected['sources']['torch'] = conf['sources']['torch']
    expected['numpy'] = conf['numpy']
    check(expected==conf and s['class_order']==LABELS and s['splits']==cache['splits']
          and seal['source_commit']==a['source_commit']==BASE and seal['protocol']==U.LOCK
          and seal['prior_results']==U.REF and a['prior_receipt_sha256']==U.RECEIPT_SHA
          and seal['sha256']=={k:sha(view.data(k)) for k in FILES}
          and a['files']=={k:sha(view.data(k)) for k in FILES if k!='audit.json'}
          and seal['passed'] and seal['recomputed'] and a['passed'] and a['prior_verified']
          and seal['passes']==2 and seal['train_graphs_per_pass']==a['train_graph_reads']==cache['train_rows']
          and a['train_edges']==cache['train_edges'] and a['group_overlap']==a['ordered_forward_calls']==0
          and a['flow_sha256']==cache['flow_sha256_expected'] and a['metadata_sha256']==cache['metadata_sha256']
          and a['c_sha256']==cache['c_sha256'] and all(not doc[k] for doc in (seal,a) for k in
          ('model_updates','formal_predictions_changed','validation_reads','test_reads','automatic_training')),
          'U archival binding drift')
    rows = U.T.unpack(view.data('held_train.jsonl.gz'))
    check(U.T.S.R.c_hash(rows)==a['c_sha256'] and U.T.S.stats.binding(rows)==s['splits']['C']['ids_sha']
          and len(rows)==seal['held_training_rows'], 'U held ID mismatch')
    return rows,s


def reproduce(repo):
    archive, prior = previous(repo)
    print('V0 pinned U receipt and training-only artifacts verified.',flush=True)
    *inputs, history = U.replay(repo)
    compare(history,prior['replay'],'S/T lineage')
    rows, design = U.analyze(*inputs)
    compare(design,prior['design'],'U design')
    compare(rows,archive,'U rows')
    for r,q in zip(rows,archive):
        check(all(np.argmax(r['scores'][k])==np.argmax(q['scores'][k]) for k in v.u.ARMS),
              'U prediction drift')
    del archive
    compare(U.stats.summarize(rows,design),prior['results'],'U0-U6 recount')
    print('V0 reproduced U0-U6 forecasts, permutations and training-internal summaries.',flush=True)
    current, box, flow, n, folds, labels, ids = inputs
    table, _, _, keys = v.u.designs(flow,box,n,folds)
    indices = [i for f in (3,4) for i in torch.where(folds==f)[0].tolist()]
    items = [dict(sample_id=ids[i]['sample_id'],group_id=ids[i]['group_id'],
                  **{k:codes[j] for k,codes in keys.items()}) for j,i in enumerate(indices)]
    check(all(all(r[k]==code for k,code in c.items()) for r,c in zip(rows,items[len(labels):])),
          'V equivalent structure drift')
    return rows,design['oof'],table,items,labels,dict(history=history, forecasts=prior['results']['forecast']
        ['tests']['matched']['all'], signals=prior['results']['signals'], verified=True, rows=len(rows))


def records(archive, outputs):
    check(len(archive)==len(outputs),'V wrong row count')
    fields = ('sample_id','group_id','label','windows','scope','file','present','seen','shared_hist',
              'shared_prefix','template_seen','d','x','y','p')
    rows = []
    for r,out in zip(archive,outputs):
        for k in ('J','DFL'):
            compare(r['scores'][k],out['main'][k],'V reference scores')
        rows.append(dict({k:r[k] for k in fields},u6=r['forecasts']['matched'],**out))
    return rows


def binding(s, rows):
    c = json.loads(CACHE.read_bytes())
    b = s['results']['u6']
    check(s['class_order']==LABELS and s['splits']==c['splits'] and s['replay']['verified']
          and s['replay']['rows']==len(rows)==s['splits']['C']['n']
          and U.T.S.stats.binding(rows)==s['splits']['C']['ids_sha']
          and U.T.S.R.c_hash(rows)==c['c_sha256'], 'V sample binding')
    check(tuple(b[k] for k in ('matched','effective','units','positive','negative','size'))==EXPECTED
          and np.allclose(b['mse'],s['replay']['forecasts']['mse'],rtol=0,atol=TOL),
          'V U6 or prior high-influence structure mismatch')
    plans = s['design']['isolation']
    check(len(plans)==5 and sum(p['c'] for p in plans)==len(rows) and
          all(p['shard']==j and p['overlap']==0 and p['c']==sum(r['shard']==j for r in rows)
              for j,p in enumerate(plans)), 'V isolation or coverage')
    for rec in [s['design']['primary'],*plans]:
        if not rec.get('supported'):
            continue
        check(len(rec['folds'])==5 and sum(p['held'] for p in rec['folds'])==rec['b'] and
              all(p['overlap']==0 and p['fit']+p['held']==rec['b'] for p in rec['folds']),
              'V OOF coverage')
        for kind in ('direct','forecasts'):
            check({rec[kind][arm]['width'] for arm in v.DIRECT}=={193+v.WIDTH}
                  and len({p['fit'] for p in rec[kind].values()})==1
                  and max(rec[kind][arm]['mixed_max'] for arm in ('D','LxP'))<TOL,
                  'V comparator budget or additivity')
    check(not s['results']['decision']['automatic_training'] and
          not s['results']['novelty_established'], 'V scope')


def compute(repo,rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archive,oof,table,items,labels,replay = reproduce(repo)
    print('V1-V4 B-only dual targets, same-width controls and direct probes.',flush=True)
    outputs,design = v.infer(table,items,labels,oof)
    rows = records(archive,outputs)
    del archive,table,outputs
    print('V5-V6 recounting both-end exclusions and group-balanced outcomes.',flush=True)
    c = json.loads(CACHE.read_bytes())
    summary = dict(class_order=LABELS,splits=c['splits'],replay=replay,design=design,
                   results=stats.summarize(rows))
    binding(summary,rows)
    files = {'config.json':dump(configuration(rev)), 'held_train.jsonl.gz':pack(rows),
             'summary.json':dump(summary), 'report.md':stats.report(summary).encode()}
    files['audit.json'] = dump(dict(source_commit=rev, protocol=LOCK, prior_receipt_sha256=RECEIPT_SHA,
        passed=True, prior_verified=True, prior_rows=len(rows), train_graph_reads=c['train_rows'],
        train_edges=c['train_edges'], group_overlap=0, flow_sha256=c['flow_sha256_expected'],
        metadata_sha256=c['metadata_sha256'], c_sha256=c['c_sha256'], structure_overlap=0,
        matched=summary['results']['u6']['matched'], effective=summary['results']['u6']['effective'],
        bootstrap=stats.BOOT, inner_group_folds=5, ordered_forward_calls=0, model_updates=0,
        validation_reads=0,test_reads=0,formal_predictions_changed=0,automatic_training=False,
        files={k:sha(b) for k,b in files.items()}))
    return files


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo',type=Path)
    parser.add_argument('rev')
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    result = compute(args.repo,args.rev)
    args.out.mkdir()
    for f,data in result.items():
        (args.out/f).write_bytes(data)
