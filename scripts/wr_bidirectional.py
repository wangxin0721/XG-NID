"""W preflight on training graphs, with V replay required before W computations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import within_structure_utility as V
import wr_stats as stats
from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import LABELS, check, dump, snapshot
from xgnid import wr_bidirectional as w

OUT = 'wr_bidirectional_v1'
LOCK = w.LOCK
BASE = 'ab2abe8b346a449297ecb0020b171aa7b4a2cb11'
REF = 'eadef4e9e509b1318e3030b9e4d92e634039b6b6'
FIRST = '64a0cf72ead91809d297aa9f89c92a9e89870b9f'
RECEIPT_SHA = '73a170b25f9a6f80376043b8a05c9d9a15695e39198e9ec4511aea71f43defad'
CACHE, RECEIPT = V.CACHE, V.RECEIPT
FILES = [*V.FILES, 'inner_b.jsonl.gz']
COUNTS = (12114, 27, 53234, 1263, 765, 769)
ORDERS = (.5644, .7586)
ZERO = dict(ordered_forward_calls=0, formal_predictions_changed=0, validation_reads=0,
            test_reads=0, model_updates=0, automatic_training=False)


def configuration(rev):
    prior = V.configuration(BASE)
    return dict(source_commit=rev, protocol=LOCK, prior_source=BASE, prior_results=REF,
                prior_receipt_sha256=RECEIPT_SHA, seed=42, sources=prior['sources'],
                training_splits=prior['training_splits'], class_order=LABELS, numpy=np.__version__,
                clean=prior['clean'], content=prior['content'], isolation=prior['isolation'],
                inner='B OOF by V5 S shard, purge held group IDs', projection=prior['projection'],
                targets=list(w.MODES), features=list(w.ARMS), weight=w.AUX, ridge=w.v.u.b.RIDGE,
                scopes=list(w.SCOPES), resamples=1000, epsilon=w.EPS,
                contrast='orthonormal W minus R, half difference square, flip expectation',
                primary=list(w.WR), reference=list(w.BS), train_only=True, formal_training=False,
                automatic_training=False)


def anchor(rows):
    """Reproduce the exploratory V finding from the exact archive, before W."""
    obs = np.array([any(r['present']) for r in rows])
    y = np.array([r['label'] for r in rows])
    pools = w.pairs(rows, y, obs)
    check(pools, 'W missing V candidate pairs')
    ix = np.unique(np.concatenate([a for ij in pools.values() for a in ij]))
    hits, orders = [], []
    for k in ('D', 'E'):
        z = np.array([r['main']['direct'][k] for r in rows])
        m = z[:,1]-z[:,3]
        orders.append(stats.avg([stats.order(m[i]-m[j]) for i,j in pools.values()]))
        hits.append(int((z[ix].argmax(1)==y[ix]).sum()))
    counts = (int(obs.sum()), len(pools), sum(len(i) for i,_ in pools.values()), len(ix), *hits)
    check(counts==COUNTS and np.allclose(orders, ORDERS, rtol=0, atol=.00005), 'V W/R anchor drift')
    return dict(counts=list(counts), D=orders[0], E=orders[1])


def previous(repo):
    view = snapshot(repo, 'origin', REF, V.OUT, V.FILES+[RECEIPT])
    check(sha(view.data(RECEIPT)) == RECEIPT_SHA, 'V receipt hash')
    seal, cfg, audit, s = (view.json(k) for k in (RECEIPT,'config.json','audit.json','summary.json'))
    expected = V.configuration(BASE)
    expected['sources']['torch'] = cfg['sources']['torch']
    expected['numpy'] = cfg['numpy']
    c = json.loads(CACHE.read_bytes())
    check(cfg==expected and seal['result_commit']==FIRST and seal['protocol']==audit['protocol']==V.LOCK
          and seal['source_commit']==audit['source_commit']==BASE and seal['prior_results']==V.REF
          and seal['passed'] and seal['recomputed'] and seal['passes']==2
          and seal['sha256']=={k:sha(view.data(k)) for k in V.FILES}
          and audit['files']=={k:sha(view.data(k)) for k in V.FILES if k!='audit.json'}
          and audit['prior_verified'] and audit['prior_receipt_sha256']==V.RECEIPT_SHA
          and audit['passed'] and audit['group_overlap']==audit['structure_overlap']==0
          and seal['train_graphs_per_pass']==audit['train_graph_reads']==c['train_rows']
          and seal['held_training_rows']==c['splits']['C']['n']
          and audit['train_edges']==c['train_edges'] and audit['c_sha256']==c['c_sha256']
          and audit['flow_sha256']==c['flow_sha256_expected'] and audit['metadata_sha256']==c['metadata_sha256']
          and all(audit[k]==v and (k=='ordered_forward_calls' or seal[k]==v) for k,v in ZERO.items()),
          'V lineage mismatch')
    rows = V.U.T.unpack(view.data('held_train.jsonl.gz'))
    V.binding(s, rows)
    wr = anchor(rows)
    print('W0 pinned V W/R anchor', wr, flush=True)
    return rows, s, wr


def reproduce(repo):
    archived, summary, wr = previous(repo)
    archive, oof, table, items, labels, replay = V.reproduce(repo)
    outputs, design = w.v.infer(table, items, labels, oof)
    rows = V.records(archive, outputs)
    del archive, outputs
    V.compare(rows, archived, 'V records')
    for r, ref in zip(rows, archived):
        for part in ('main','isolated'):
            for arm in w.v.DIRECT:
                check(np.argmax(r[part]['direct'][arm])==np.argmax(ref[part]['direct'][arm]),
                      'V classification drift')
    del archived
    V.compare(replay, summary['replay'], 'V replay')
    V.compare(design, summary['design'], 'V designs')
    V.compare(V.stats.summarize(rows), summary['results'], 'V statistics')
    V.compare(anchor(rows), wr, 'V rank reproduction')
    print('W0 matched V rows, predictions and all panels.', flush=True)
    return rows, table, items, labels, wr


def records(archive, items, labels, result):
    keep = ('sample_id','group_id','d','x','y','p','filled')
    flags = ('windows','seen','shared_hist','shared_prefix','template_seen','scope')
    nb = len(labels)
    b, c = [], []
    for i, r in enumerate(items):
        row = {k:r[k] for k in keep}
        row['shard'] = w.v.shard(row)
        if i < nb:
            row.update(label=int(labels[i]), inner=result['inner'][i])
            b.append(row)
            continue
        j = i-nb
        old = archive[j]
        check(all(r[k]==old[k] for k in keep[:-1]) and bool(r['filled'])==any(old['present']),
              'W metadata drift')
        row.update({k:old[k] for k in flags})
        row['label'] = old['label']
        for part in ('main','isolated'):
            row[part] = result[part][j]
            if row['filled']:
                for arm in w.v.DIRECT:
                    z = row[part]['base'][arm]
                    q = old[part]['direct'][arm]
                    check(np.allclose(z,q,rtol=0,atol=1e-9) and np.argmax(z)==np.argmax(q),
                          'W direct readout differs from V')
        c.append(row)
    return b, c


def binding(b, c, specs, cache):
    check(len({r['sample_id'] for r in b+c})==len(b)+len(c) and
          not {r['group_id'] for r in b}.intersection(r['group_id'] for r in c)
          and V.U.T.S.R.c_hash(c)==cache['c_sha256'], 'W ID/label drift')
    for rows, part, f in [(b, 'B', 3), (c, 'C', 4)]:
        src = cache['splits'][part]
        check(len(rows)==src['n'] and V.U.T.S.stats.binding(rows)==src['ids_sha']
              and all(w.v.u.b.fold(r['group_id'])==f and r['shard']==w.v.shard(r)
                      for r in rows), 'W split drift')
    for key in ('main','isolated','inner'):
        info = [q for q in specs if q['name']==key]
        rows = b if key=='inner' else c
        check(len(info)==(1 if key=='main' else 5) and sum(q['held'] for q in info)==len(rows),
              'W incomplete folds')
        for j, q in enumerate(info):
            subset = rows if key=='main' else [r for r in rows if r['shard']==j]
            purge = {r['group_id'] for r in subset} if key == 'inner' else set()
            fit = [r for r in b if key=='main' or (r['shard']!=j and r['group_id'] not in purge)]
            eligible = np.array([bool(r['filled']) for r in fit])
            pool = w.pairs(fit, np.array([r['label'] for r in fit]), eligible)
            check(q['fit']==len(fit) and q['observed']==int(eligible.sum())
                  and q['groups']==len(pool) and q['pairs']==sum(len(i) for i,_ in pool.values())
                  and all(q['arms'][a]['fit']==q['observed'] for a in w.ARMS)
                  and q['held']==len(subset) and q['shard']==(None if key=='main' else j)
                  and q['group_overlap']==0 and (key=='main' or not q['shared_structures'])
                  and all(q['arms'][a]['width']==257 for a in w.v.DIRECT)
                  and all(q['arms'][a]['mixed']<1e-9 for a in ('D','LxP'))
                  and q['arms']['P']['width']==96 and q['supported']==(q['groups']>=2),
                  'W shape/isolation drift')
            for scope, mask in w.masks(subset, key=='inner').items():
                expected = {s:len(d) for s,(_,d) in w.contexts(subset, mask).items()}
                for i, r in enumerate(subset):
                    count = expected.get(w.v.structure(r),0) if mask[i] else 0
                    check(r[key]['foreign'].get(scope,{}).get('n',0)==count, 'Foreign X support drift')


def summarize(b, c, specs, prior, cache):
    binding(b, c, specs, cache)
    panels = stats.recount(c)
    panels.update(stats.recount(b, True))
    a = panels['main']
    t = a['wr']
    check([a['content']['n'], t['groups'], t['pairs'], t['endpoints'],
           *(a['endpoints']['scores'][k+'_base']['correct'] for k in ('D','E'))]==prior['counts']
          and all(abs(t['averages'][k+'_base']['order']-prior[k])<1e-9 for k in ('D','E')),
          'W0 recount drift')
    return dict(class_order=LABELS, splits=cache['splits'], replay=prior, design=specs,
                results=panels, decision=stats.decisions(panels, specs))


def compute(repo, rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archive, table, items, labels, prior = reproduce(repo)
    flags = [{k:r[k] for k in ('sample_id','seen','shared_hist','shared_prefix',
                                  'template_seen','windows')} for r in archive]
    result, specs = w.infer(table, items, labels, flags)
    b, c = records(archive, items, labels, result)
    del table, archive, result
    print('W4-W6 recounting matched controls, support and eight-way decisions.', flush=True)
    cache = json.loads(CACHE.read_bytes())
    s = summarize(b, c, specs, prior, cache)
    files = {'config.json':dump(configuration(rev)), 'report.md':stats.report(s).encode(),
             'held_train.jsonl.gz':pack(c), 'inner_b.jsonl.gz':pack(b), 'summary.json':dump(s)}
    files['audit.json'] = dump(dict(source_commit=rev, protocol=LOCK, prior_results=REF,
        prior_receipt_sha256=RECEIPT_SHA, passed=True, prior_verified=True,
        train_graph_reads=cache['train_rows'], train_edges=cache['train_edges'],
        metadata_sha256=cache['metadata_sha256'], flow_sha256=cache['flow_sha256_expected'],
        c_sha256=cache['c_sha256'], b_rows=len(b), c_rows=len(c), group_overlap=0,
        isolated_overlap=0, matched=prior['counts'][3], paired=prior['counts'][2],
        files={k:sha(v) for k,v in files.items()}, **ZERO))
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', type=Path)
    parser.add_argument('rev')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = compute(args.repo, args.rev)
    args.out.mkdir()
    for k, data in result.items():
        (args.out/k).write_bytes(data)
