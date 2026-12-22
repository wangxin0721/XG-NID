"""X0 provenance and X1–X6 train-only scan. Keep all graph I/O on the pinned U path."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import LABELS, check, dump, snapshot
import wr_bidirectional as W
from xgnid import residual_evidence as x
import residual_evidence_stats as stats

OUT = 'residual_evidence_v1'
BASE = '1461e1887b2e861b88ab5f7d71457174e306b91b'
REF = '6f08e927f3b02c77bcbb44a82067ad2a44a9d9f4'
FIRST = '0d74778fb739011362911d76896f1c64d2fdc450'
RECEIPT_SHA = '7db3059ffc32d16c0a1797dc666d227dbd922fd244b68cf8c99c6c1958c59cda'
LOCK, CACHE, RECEIPT, ZERO = x.LOCK, W.CACHE, W.RECEIPT, W.ZERO
FILES = ['config.json','b_oof.jsonl.gz','held_train.jsonl.gz','summary.json','report.md','audit.json']
OBS = W.COUNTS[0]
FIELDS = ('sample_id','group_id','d','x','y','p','filled')
HOLD = ('label','scope','windows','seen','shared_hist','shared_prefix','template_seen')
unpack = W.V.U.T.unpack


def configuration(rev):
    old = W.configuration(BASE)
    return dict(source_commit=rev,protocol=LOCK,prior_source=BASE,prior_results=REF,
                prior_receipt_sha256=RECEIPT_SHA,sources=old['sources'],class_order=LABELS,
                training_splits=old['training_splits'],clean=old['clean'],content=old['content'],
                seed=42,fold='U6 group_id 5-fold on B then B to C',families=list(x.FAMILIES),
                projection='PCG64(42) tanh standard normal/sqrt(input_width)',width=x.WIDTH,
                scores_order=[list(x.PATHS),list(x.ARMS),LABELS],
                paths={k:[a,b,list(c),d] for k,(a,b,c,d) in x.PATHS.items()},
                errors_order={k:['included','excluded','denominator']+s for k,s in x.BLOCKS},
                overlap_scale='train observation sd per coordinate',ridge=x.u.b.RIDGE,
                draws=stats.DRAWS,bootstrap=stats.BOOT,tolerance=x.EPS,
                torch=str(torch.__version__),numpy=np.__version__,train_only=True,
                automatic_training=False,formal_training=False)


def previous(repo):
    view = snapshot(repo,'origin',REF,W.OUT,W.FILES+[RECEIPT])
    check(sha(view.data(RECEIPT))==RECEIPT_SHA, 'X0 W receipt hash')
    seal,cfg,a,s = (view.json(k) for k in (RECEIPT,'config.json','audit.json','summary.json'))
    expected = W.configuration(BASE)
    expected['sources']['torch'] = cfg['sources']['torch']
    expected['numpy'] = cfg['numpy']
    cache = json.loads(CACHE.read_bytes())
    check(cfg==expected and seal['result_commit']==FIRST and seal['protocol']==a['protocol']==W.LOCK
          and seal['source_commit']==a['source_commit']==BASE and seal['prior_results']==W.REF
          and seal['passed'] and seal['recomputed'] and seal['passes']==2
          and seal['sha256']=={k:sha(view.data(k)) for k in W.FILES}
          and a['files']=={k:sha(view.data(k)) for k in W.FILES if k!='audit.json'}
          and a['prior_verified'] and a['prior_receipt_sha256']==W.RECEIPT_SHA
          and a['passed'] and a['group_overlap']==a['isolated_overlap']==0
          and seal['train_graphs_per_pass']==a['train_graph_reads']==cache['train_rows']
          and seal['held_training_rows']==a['c_rows']==cache['splits']['C']['n']
          and a['b_rows']==cache['splits']['B']['n'] and a['train_edges']==cache['train_edges']
          and a['c_sha256']==cache['c_sha256'] and a['flow_sha256']==cache['flow_sha256_expected']
          and a['metadata_sha256']==cache['metadata_sha256']
          and a['matched']==seal['matched_diagnostic_rows']==W.COUNTS[3] and a['paired']==W.COUNTS[2]
          and all(a[k]==v and (k=='ordered_forward_calls' or seal[k]==v) for k,v in ZERO.items()),
          'X0 W lineage')
    b,c = (unpack(view.data(k)) for k in ('inner_b.jsonl.gz','held_train.jsonl.gz'))
    W.V.compare(W.summarize(b,c,s['design'],s['replay'],cache),s,'X0 W recount')
    check(W.stats.report(s).encode()==view.data('report.md'),'W report binding')
    print('X0 verified W receipt, scores, panels and membership.',flush=True)
    return [{k:r[k] for k in FIELDS+('label',)} for r in b], [
        {k:r[k] for k in FIELDS+HOLD} for r in c]


def reproduce(repo):
    b,c = previous(repo)
    archive,table,items,labels,_ = W.reproduce(repo)
    n = len(labels)
    check(len(b)==n and len(c)==len(archive)==len(items)-n and labels.tolist()==[r['label'] for r in b],
          'W row count or B label drift')
    for r,old in zip(items,b+c):
        check(all(r[k]==old[k] for k in FIELDS),'X0 W input equality codes')
    for i,(r,old) in enumerate(zip(archive,c)):
        check(all(r[k]==old[k] for k in HOLD) and
              list(map(bool,r['present']))==table['M'][n+i,:2].bool().tolist(), 'X0 W held flags')
    print('X0 train-only feature reconstruction agrees with W.',flush=True)
    return table,b,c


def binding(b,c,cache,design):
    for name,rows,part in [('B',b,3),('C',c,4)]:
        meta = cache['splits'][name]
        check(len(rows)==meta['n'] and W.V.U.T.S.stats.binding(rows)==meta['ids_sha']
              and all(x.u.b.fold(r['group_id'])==part and 0<=r['label']<8 and
                      0<=r['windows']<20 and 0<=r['filled']<=r['windows']+1 and
                      len(r['present'])==2 and any(r['present'])==bool(r['filled']) for r in rows),
              'X membership or coverage '+name)
    check(W.V.U.T.S.R.c_hash(c)==cache['c_sha256'] and sum(bool(r['filled']) for r in c)==OBS,
          'X0 C coverage or labels')
    ids = [{k:r[k] for k in ('sample_id','group_id')} for r in b+c]
    folds,actual = x.plan(ids,torch.tensor([r['label'] for r in b]))
    check(design==actual,'X0 group partitions')
    for j,(_,ix) in enumerate(folds[:5]):
        check(all(b[i]['fold']==j for i in ix.tolist()),'B OOF assignment')
    check(all(set(r)==set(FIELDS+('label','fold','windows','present','errors')) for r in b)
          and all(set(r)==set(FIELDS+HOLD+('present','errors','scores')) for r in c),
          'X output fields')


def recount(b,c,cache,design):
    binding(b,c,cache,design)
    return stats.summarize(b,c,design)


def compute(repo,rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    table,b,c = reproduce(repo)
    ids = [{k:r[k] for k in ('sample_id','group_id')} for r in b+c]
    labels = torch.tensor([r['label'] for r in b])
    print('X1–X4 fitting closed-form, group-held-out conditional probes on B only.',flush=True)
    outputs,design = x.infer(table,ids,labels)
    windows = table['N'].argmax(1).tolist()
    present = table['M'][:,:2].bool().tolist()
    for i,r in enumerate(b+c):
        r['errors'] = {k:v[0][i].tolist() for k,v in outputs.items()}
        r['present'] = present[i]
        if i<len(b):
            r.update(windows=windows[i],fold=x.u.bucket(r['group_id']))
        else:
            check(r['windows']==windows[i],'X windows differ from W')
            r['scores'] = {k:v[1][i-len(b)].tolist() for k,v in outputs.items()}
    del table,outputs
    print('X5–X6 counting matched exchanges, group sensitivity and eight-way decisions.',flush=True)
    cache = json.loads(CACHE.read_bytes())
    s = recount(b,c,cache,design)
    files = {'config.json':dump(configuration(rev)),'b_oof.jsonl.gz':pack(b),
             'held_train.jsonl.gz':pack(c),'summary.json':dump(s),'report.md':stats.report(s).encode()}
    files['audit.json'] = dump(dict(source_commit=rev,protocol=LOCK,prior_results=REF,
        prior_receipt_sha256=RECEIPT_SHA,prior_verified=True,passed=True,
        train_graph_reads=cache['train_rows'],train_edges=cache['train_edges'],
        metadata_sha256=cache['metadata_sha256'],flow_sha256=cache['flow_sha256_expected'],
        c_sha256=cache['c_sha256'],b_rows=len(b),c_rows=len(c),group_overlap=0,
        matched=OBS,matched_definition='C with observable payload, not exchangeable count',
        actual_exchanges={k:t['support']['matched'] for k,t in s['paths'].items()},
        files={k:sha(v) for k,v in files.items()},**ZERO))
    return files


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
