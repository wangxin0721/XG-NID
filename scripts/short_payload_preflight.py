"""Train-only T0–T6. Reproduce S before computing any new diagnostic."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import LABELS, check, dump, snapshot
import packet_content_preflight as S
import short_payload_stats as stats
from xgnid import short_payload as t

OUT = 'short_payload_preflight_v1'
LOCK = '365a7c621c24704f872f6c6f924fab9f6713e1a2'
BASE = 'ac6f1502aba296d287ad08250f016670de4e4293'
REF = '3f2896b011f1cd2d60427351464b48d6e2d30ceb'
RECEIPT_SHA = '56819f79c99248bb792df260cf2a6b8635800baa1ce82154c632574641ecb4ea'
FILES, RECEIPT = S.FILES, S.RECEIPT
CACHE = S.DOCS/(S.OUT+'_cache.json')


def configuration(rev):
    prev = S.configuration(BASE)
    return dict(source_commit=rev, protocol=LOCK, prior_source=BASE, prior_results=REF,
                prior_receipt_sha256=RECEIPT_SHA, sources=prev['sources'], training_splits=prev['training_splits'],
                column_sha256=prev['column_sha256'], clean=prev['flow_columns_zero_based']['clean'],
                context=list(t.CONTEXT), context_names=[prev['column_names'][i] for i in t.CONTEXT],
                primary='C single observed Benign / Spoofing within shared strata',
                matched='S2 same joint, extra and interaction same layout, extra also same P',
                s_counts=list(stats.EXPECTED), eligibility=list(stats.FILTERS), arms=list(t.ARMS),
                reference='A exact layout, at least 2, window-specific no-intercept ridge',
                content=prev['packet'], template='first min(16,valid) high nibbles per nonempty packet',
                same_P='equal directional histogram, not necessarily equal bytes',
                ridge=prev['ridge'], seed=42, rng='PCG64', numpy=np.__version__,
                rotations=stats.DRAWS, bootstrap=stats.BOOT, tie_atol=1e-12, change_atol=t.EPS,
                train_only=True, formal_training=False, automatic_training=False)


def previous(repo):
    view = snapshot(repo, 'origin', REF, S.OUT, FILES+[RECEIPT])
    check(sha(view.data(RECEIPT)) == RECEIPT_SHA, 'Wrong S receipt')
    seal, cfg, audit, summary = (view.json(k) for k in (RECEIPT,'config.json','audit.json','summary.json'))
    expected = S.configuration(BASE)
    expected['sources']['torch'] = cfg['sources']['torch']
    check(cfg == expected and seal['source_commit'] == audit['source_commit'] == BASE
          and seal['protocol'] == audit['protocol'] == S.LOCK and seal['prior_results'] == S.REF
          and seal['passed'] and seal['recomputed'] and seal['passes'] == 2
          and seal['sha256'] == {k:sha(view.data(k)) for k in FILES}
          and audit['files'] == {k:sha(view.data(k)) for k in FILES if k != 'audit.json'}
          and summary['class_order'] == LABELS and audit['passed'] and audit['prior_verified']
          and audit['prior_predictions_checked'] == 149024 and audit['train_graph_reads'] == 107621
          and not audit['automatic_training'] and not seal['automatic_training']
          and all(d[k] == 0 for d in (seal,audit) for k in
                  ('model_updates','validation_reads','test_reads','formal_predictions_changed'))
          and audit['ordered_forward_calls'] == audit['group_overlap'] == 0, 'S archive mismatch')
    rows = unpack(view.data('held_train.jsonl.gz'))
    check(S.R.c_hash(rows) == audit['c_sha256'] == json.loads(CACHE.read_bytes())['c_sha256']
          and S.stats.binding(rows) == summary['splits']['C']['ids_sha'], 'S row order drift')
    S.stats.validate(rows)
    stats.original(rows)
    return rows, summary


def unpack(content):
    return [json.loads(line) for line in gzip.decompress(content).splitlines()]


def compare(records, archived):
    maximum, predictions = 0., 0
    check(len(records)==len(archived), 'Wrong C size')
    for x,y in zip(records, archived):
        check({k:v for k,v in x.items() if k != 'out'} == {k:v for k,v in y.items() if k != 'out'},
              'S input, duplicate or assignment mismatch')
        if not x['windows']:
            check(x['out'] == y['out'] == None, 'Zero-window outcome')
            continue
        for name in S.p.COLUMNS:
            a,b = x['out'][name], y['out'][name]
            check(all(a[k]==b[k] for k in ('pred','changed_P','changed_cross','changed_u','u')), 'S decision drift')
            for i,j in zip(a['margin'],b['margin']):
                if i is None or j is None:
                    check(i is j, 'Missing S margin')
                else:
                    predictions += 1
                    maximum = max(maximum,abs(i-j))
                    check(abs(i-j)<=t.EPS, 'S margin drift')
    return dict(predictions=predictions, max_abs_error=maximum, changes=0)


def replay(repo, archived, prev):
    data = S.load_cache(repo)
    cache = json.loads(CACHE.read_bytes())
    check(S.cache_document(data) == cache, 'S train cache drift')
    old, ref, rows, n, meta, history, r_archive = data
    graphs = S.TrainingScan(repo,rows)
    graphs.content = t.Blocks(len(rows))
    flow, complete, topology = S.R.N.first.original(graphs,n,meta)
    check(graphs.reads == len(rows) and complete.all() and topology == ref['relation_in_degrees']
          and sha(flow.numpy().tobytes()) == old['flow_sha256'], 'Train graph drift')
    check(S.R.N.verify_columns(graphs.trace,flow,n) == len(rows), 'Column coverage')
    codes, provenance = S.R.source_review(graphs)
    check(provenance == history['provenance'] and
          S.R.prior.p.field_checks(flow) == history['original_fields'], 'Flow provenance')
    inputs = S.R.N.history.identity(rows,n,meta,complete,old,ref)
    records, counts = S.R.support(inputs,n,meta,history,r_archive)
    folds = inputs[3]
    c = torch.where(folds == 4)[0].tolist()
    check([codes[i] for i in c] == [v['file'] for v in r_archive] and counts == prev['coverage']
          and inputs[5] == prev['splits'], 'Source or training split mismatch')
    labels_b = torch.as_tensor(inputs[2])[folds == 3]
    S.replay(flow,n,meta,folds,labels_b,r_archive)
    box = graphs.content
    check(dict(box.count) == prev['packets'], 'Packet coverage drift')
    for record, key, prior in zip(records,box.keys(flow,n,folds),r_archive):
        record.pop('overlap')
        record.update(key,file=prior['file'])
    mapping = S.p.s.partners(inputs[0],inputs[1],n,folds)
    check(torch.equal(torch.where(n == 1,-1,mapping),inputs[4]), 'S donor mismatch')
    print('T0 replaying S0-S6 and fixed interventions',flush=True)
    S.diagnose(flow,box.tensors(n),n,folds,mapping,labels_b,records)
    checks = compare(records,archived)
    stats.original(records)
    return records, box, flow, n, folds, labels_b, checks


def compute(repo, rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archived, prev = previous(repo)
    print('Verified S publication and original +31. Checking training graphs.',flush=True)
    records, box, flow, n, folds, labels_b, checks = replay(repo,archived,prev)
    del archived
    print('T0 passed',checks,'Preparing A-only estimates and B-only diagnostic readouts.',flush=True)
    for record, flags in zip(records,box.novelty(folds)):
        record.update(flags)
    context = t.contexts(flow,box,n,folds,labels_b,records)
    del box, flow, n, folds, labels_b
    print('Recounting T1-T6 on C. No threshold selection or formal training.',flush=True)
    results = stats.summarize(records)
    summary = dict(splits=prev['splits'], class_order=LABELS, coverage=prev['coverage'],
                   packets=prev['packets'], replay=checks, context=context, results=results)
    cache = json.loads(CACHE.read_bytes())
    files = {'config.json':dump(configuration(rev)), 'held_train.jsonl.gz':pack(records),
             'summary.json':dump(summary), 'report.md':stats.report(summary).encode()}
    files['audit.json'] = dump(dict(source_commit=rev, protocol=LOCK, prior_receipt_sha256=RECEIPT_SHA,
        passed=True, prior_verified=True, prior_predictions_checked=checks['predictions'],
        train_graph_reads=cache['train_rows'], train_edges=cache['train_edges'], group_overlap=0,
        flow_sha256=cache['flow_sha256_expected'], metadata_sha256=cache['metadata_sha256'],
        c_sha256=S.R.c_hash(records), new_readouts=2*len(t.ARMS), rotations=stats.DRAWS, bootstrap=stats.BOOT,
        ordered_forward_calls=0, model_updates=0, formal_predictions_changed=0,
        validation_reads=0, test_reads=0, automatic_training=False,
        files={k:sha(v) for k,v in files.items()}))
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', type=Path)
    parser.add_argument('rev')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    payload = compute(args.repo,args.rev)
    args.out.mkdir()
    for name,content in payload.items():
        (args.out/name).write_bytes(content)
