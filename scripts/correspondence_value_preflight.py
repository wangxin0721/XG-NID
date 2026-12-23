"""Y: train-only inputs, X replay and export. No model checkpoint or inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dpti_replay import check, dump, snapshot, LABELS
from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
import residual_evidence_preflight as X
import correspondence_value_trace as anomaly
import correspondence_value_stats as stats
from xgnid import correspondence_value as y

OUT = 'correspondence_value_v1'
LOCK, CACHE, RECEIPT, ZERO = y.LOCK, X.CACHE, X.RECEIPT, X.ZERO
BASE = '6b35f1f79d02bb02d7d60b5acd2a1c51c509a490'
REF = '11065936c3db6bca9a658a5ade9ec1a5eb9bf3fb'
FIRST = '8fc29401b9c0a6cff1be48dd2c11202a6e63407e'
RECEIPT_SHA = '296cc9626ed5bc069633f67907bb084f9665b48fa33e97ce0d04b58a3010cc55'
FILES = [*X.FILES,'forecasts.jsonl.gz']
COUNTS = dict(payload=9122,flow=5053,layout=186)
OBS = COUNTS['payload']
HELD = 'held_train.jsonl.gz'
FIT = 'b_oof.jsonl.gz'
TOL = 1e-9
BOTH = ('sample_id','group_id','label','d','x','y','p','filled','windows')
unpack = X.unpack


def configuration(rev):
    prior = X.configuration(BASE)
    return dict(source_commit=rev,protocol=LOCK,prior_source=BASE,prior_results=REF,
        prior_receipt_sha256=RECEIPT_SHA,prior_snapshot=FIRST,prior_protocol=X.LOCK,
        history=[X.W.REF,X.REF],sources=prior['sources'],class_order=LABELS,
        training_splits=prior['training_splits'],paths=prior['paths'],clean=prior['clean'],
        content=prior['content'],column_sha256=anomaly.COLUMN_SHA,extremes=list(anomaly.LOCKED),
        score_axes=[list(y.FAMILIES),list(y.PATHS),['receiver','double'],LABELS],
        forecast_axes=[['main','purged'],list(y.HEADS)],targets=['a','v','b','t'],
        projection='PCG64(42), 3 x 8 x 64 / sqrt(8), tanh',width=88,ridge=y.RIDGE,
        folds='B group 5 outer x 4 inner. C X scores. Value purge by receiver hash mod 5',
        seed=42,draws=y.DRAWS,bootstrap=y.BOOT,epsilon=y.EPS,tolerance=TOL,
        torch=str(torch.__version__),numpy=np.__version__,train_only=True,
        formal_training=False,automatic_training=False)


def previous(repo):
    view = snapshot(repo,'origin',REF,X.OUT,X.FILES+[RECEIPT])
    check(sha(view.data(RECEIPT))==RECEIPT_SHA,'Y0 X receipt hash')
    seal,cfg,a,s = (view.json(k) for k in (RECEIPT,'config.json','audit.json','summary.json'))
    expected = X.configuration(BASE)
    expected['sources']['torch'] = cfg['sources']['torch']
    for k in ('torch','numpy'):
        expected[k] = cfg[k]
    cache = json.loads(CACHE.read_bytes())
    check(expected==cfg and seal['passed'] and seal['recomputed'] and seal['result_commit']==FIRST
          and seal['source_commit']==a['source_commit']==BASE and seal['protocol']==a['protocol']==X.LOCK
          and seal['prior_results']==a['prior_results']==X.REF and a['prior_receipt_sha256']==X.RECEIPT_SHA
          and a['passed'] and a['prior_verified'] and a['group_overlap']==0 and seal['passes']==2
          and seal['train_graphs_per_pass']==a['train_graph_reads']==cache['train_rows']
          and a['metadata_sha256']==cache['metadata_sha256'] and a['flow_sha256']==cache['flow_sha256_expected']
          and a['c_sha256']==cache['c_sha256'] and a['train_edges']==cache['train_edges']
          and seal['held_training_rows']==a['c_rows']==cache['splits']['C']['n']
          and seal['matched_diagnostic_rows']==a['matched']==X.OBS and a['actual_exchanges']==COUNTS
          and seal['sha256']=={k:sha(view.data(k)) for k in X.FILES}
          and a['files']=={k:sha(view.data(k)) for k in X.FILES if k!='audit.json'}
          and all(a[k]==v and (k=='ordered_forward_calls' or seal[k]==v) for k,v in ZERO.items()),
          'Y0 X lineage')
    b,c = (unpack(view.data(k)) for k in (FIT,HELD))
    X.W.V.compare(X.recount(b,c,cache,s['design']),s,'X archived summary')
    check(X.stats.report(s).encode()==view.data('report.md'),'X report')
    anomaly.identify(c)
    print('Y0 X scores and summary recounted. Both fixed Recon rows present.',flush=True)
    return b,c,s


def historical(repo,c):
    history = [{} for _ in c]
    for stage,base in ((X.W,X.W.V),(X,X.W)):
        view = snapshot(repo,'origin',stage.REF,base.OUT,[RECEIPT,HELD])
        seal = view.json(RECEIPT)
        check(sha(view.data(RECEIPT))==stage.RECEIPT_SHA and seal['passed'] and seal['recomputed']
              and seal['sha256'][HELD]==sha(view.data(HELD)) and seal['source_commit']==stage.BASE,
              'Y0 historical receipt')
        rows = unpack(view.data(HELD))
        check(len(rows)==len(c) and all(all(r[k]==a[k] for k in BOTH if k!='filled')
              for r,a in zip(rows,c)),'Y0 V/W order or label')
        if stage is X:
            z = X.W.stats.expanded(rows,'main')
            for i,t in enumerate(history):
                t.update(W_base=z['E_base'][i].tolist(),W_pair=z['E_pair'][i].tolist())
        else:
            for r,t in zip(rows,history):
                t['V'] = r['main']['forecasts']['E'][1]
        del rows
    return history


def replay(table,b,c,old_b,old_c,summary):
    ids = [{k:r[k] for k in ('sample_id','group_id')} for r in b+c]
    labels = torch.tensor([r['label'] for r in b])
    check(len(b)==len(old_b) and len(c)==len(old_c),'Y0 row counts')
    results,design = y.x.infer(table,ids,labels)
    check(design==summary['design'],'Y0 X fold assignment')
    windows = table['N'].argmax(1).tolist()
    present = table['M'][:,:2].bool().tolist()
    for i,(r,v) in enumerate(zip(b+c,old_b+old_c)):
        check(all(v[k]==value for k,value in r.items()) and v['windows']==windows[i]
              and v['present']==present[i],'Y0 X metadata')
        if i<len(b):
            r.update(fold=y.x.u.bucket(r['group_id']),windows=windows[i])
            check(v['fold']==r['fold'],'Y0 B fold')
    scores,errors = [],{}
    for f in y.FAMILIES:
        err,z = results[f]
        diff = np.max(abs(err-np.asarray([r['errors'][f] for r in old_b+old_c])))
        archived = np.asarray([r['scores'][f] for r in old_c])
        gap = np.max(abs(z-archived))
        check(diff<=TOL and gap<=TOL and np.array_equal(z.argmax(-1),archived.argmax(-1)),
              'Y0 X errors or scores drift '+f)
        errors[f] = dict(max_error=float(diff),max_score_gap=float(gap),decision_changes=0)
        scores.append(archived[:,:,[0,4]])
    return np.stack(scores,axis=1),errors


def anonymize(b,c,fit,held,history):
    # Dense ranks preserve the exact sort order required by X5. No original IDs are exported.
    ranks = {k:{v:i for i,v in enumerate(sorted({r[k] for r in b+c}))}
             for k in ('sample_id','group_id')}
    def one(r,i,z,train):
        item = {k:r[k] if k not in ranks else ranks[k][r[k]] for k in BOTH}
        item.update(i=i,scores=z.tolist())
        if train:
            item['fold'] = r['fold']
        else:
            strict = bool(r['filled'] and not (any(r['seen']) or r['shared_prefix'] or r['shared_hist']))
            item.update(strict=strict,novel=strict and not r['template_seen'],legacy=history[i])
        return item
    return ([one(r,i,fit[i],True) for i,r in enumerate(b)],
            [one(r,i,held[i],False) for i,r in enumerate(c)])


def identity(b,c):
    fields = BOTH+('i','scores')
    for rows,more in ((b,('fold',)),(c,('strict','novel','legacy'))):
        check(all(set(r)==set(fields+more) and r['i']==i and 0<=r['label']<8 and
                  0<=r['filled']<=r['windows']+1<=20 and all(type(r[k]) is int for k in BOTH)
                  for i,r in enumerate(rows)), 'Y exported fields')
    check(sorted(r['sample_id'] for r in b+c)==list(range(len(b)+len(c))) and
          not {r['group_id'] for r in b}.intersection(r['group_id'] for r in c),'Y duplicate or leak')
    check(all(set(r['legacy'])=={'V','W_base','W_pair'} and type(r['strict']) is bool and
              type(r['novel']) is bool for r in c),'Historical fields')
    return sha(dump([[r[k] for k in BOTH]+([r['fold']] if 'fold' in r else [r['strict'],r['novel']])
                     for r in b+c]))


def verify_x5(s,prior):
    for k,p in s['paths'].items():
        anchor = prior['paths'][k]
        X.W.V.compare(p['swap']['support'],anchor['support'],'X5 selection')
        for f in y.FAMILIES:
            a = p['swap']['models'][f]['sse']
            old = anchor['models'][f]['matched']
            check(np.allclose(a['gap_by_draw'],old['by_draw'],rtol=0,atol=TOL) and
                  abs(a['rate_per_structure']['mean']-old['equal_cell'])<=TOL and
                  abs(a['rate_per_structure']['min_delete']-old['min_delete'])<=TOL,'X5 exchange drift')


def recount(b,c,design,trace):
    check(design['binding']==identity(b,c),'Y binding')
    _,counts = zip(*y.plan(b))
    check([[len(f[-1][0]),len(f[-1][1])] for f in counts]==
          [[a['train'],a['held']] for a in design['nested']],'Y fold counts')
    for f in y.FAMILIES:
        k = y.FAMILIES.index(f)
        qz = np.array([r['scores'][k][1] for r in c])
        rows = trace[f]['cases']
        ids = [r['i'] for r in rows]
        result = anomaly.sensitivity(np.array([r['label'] for r in c]),qz[:,0],qz[:,1],ids)
        X.W.V.compare(result,trace[f]['sensitivity'],'Y1 harm share')
        for i,r in zip(ids,rows):
            truth = np.eye(8)[c[i]['label']]
            check(r['windows']==c[i]['windows'] and r['filled']==c[i]['filled'] and r['sum_error']<=TOL
                  and all(abs(float(np.square(truth-score).sum())-r[key]['sse'])<=TOL and
                          LABELS[score.argmax()]==r[key]['pred'] for key,score in
                          zip(('receiver','full'),qz[i])),'Y1 held outcomes')
            for col in r['top']:
                m = np.asarray(col['message'])
                check(abs(np.linalg.norm(m)-col['message_norm'])<=TOL and
                      abs(float(np.square(truth-(qz[i,1]-m)).sum())-col['without']['sse'])<=TOL,
                      'Y1 removal')
    return stats.summarize(b,c,design,trace)


def build(rev,b,c,design,trace,summary,export,cache):
    files = {'config.json':dump(configuration(rev)),FIT:pack(b),HELD:pack(c),
             'forecasts.jsonl.gz':pack(export),'summary.json':dump(summary),
             'report.md':stats.report(summary).encode()}
    files['audit.json'] = dump(dict(source_commit=rev,protocol=LOCK,prior_results=REF,
        prior_receipt_sha256=RECEIPT_SHA,prior_verified=True,passed=True,
        train_graph_reads=cache['train_rows'],train_edges=cache['train_edges'],
        metadata_sha256=cache['metadata_sha256'],flow_sha256=cache['flow_sha256_expected'],
        c_sha256=cache['c_sha256'],b_rows=len(b),c_rows=len(c),group_overlap=0,
        matched=summary['paths']['payload']['swap']['support']['matched'],
        matched_definition='C payload X5 matched rows before sign and mixed-label checks',
        actual_exchanges={k:t['swap']['support']['matched'] for k,t in summary['paths'].items()},
        x_replay=design['replay'],binding=design['binding'],history=[X.W.RECEIPT_SHA,X.RECEIPT_SHA],
        recon_indices=[r['i'] for r in trace['linear']['cases']],column_sha256=anomaly.COLUMN_SHA,
        files={k:sha(v) for k,v in files.items()},**ZERO))
    return files


@torch.no_grad()
def compute(repo,rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print('Y0 reconstructing X and earlier training-only inputs',flush=True)
    table,b,c = X.reproduce(repo)
    old_b,old_c,prior = previous(repo)
    z,gaps = replay(table,b,c,old_b,old_c,prior)
    del old_b,old_c
    legacy = historical(repo,c)
    print('Y1 tracing 33 coordinates for both fixed Recon cases',flush=True)
    anomaly.identify(c)
    trace = anomaly.trace(table,b,c,z)
    fit,nested = y.nested({k:v[:len(b)] for k,v in table.items() if k in
        ('N','M','D','DF','DL','DLP','DFL','J','Flow','Packet')},
        [{k:r[k] for k in ('group_id','fold')} for r in b],torch.tensor([r['label'] for r in b]))
    del table
    b,c = anonymize(b,c,fit,z,legacy)
    del fit,z,legacy
    design = dict(binding=identity(b,c),nested=nested,replay=gaps)
    print('Y2–Y6 checking blind exchanges, utility predictions and controls',flush=True)
    s,export = recount(b,c,design,trace)
    verify_x5(s,prior)
    cache = json.loads(CACHE.read_bytes())
    return build(rev,b,c,design,trace,s,export,cache)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('repo',type=Path)
    p.add_argument('rev')
    p.add_argument('out',type=Path)
    args = p.parse_args()
    result = compute(args.repo,args.rev)
    args.out.mkdir()
    for name,data in result.items():
        (args.out/name).write_bytes(data)
