"""R0-R6. Restrict reads to the P archive, fixed training identifiers, and their original graphs."""
import argparse
import gzip
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import LABELS, check, dump, snapshot
import flow_context_source_preflight as prior
import flow_rolling_source_stats as stats
from xgnid import flow_rolling_source as r

OUT = 'flow_rolling_source_preflight_v1'
LOCK = '664fbdf0b0f17e51b87ac745fda38654e60b47d4'
BASE = '0a976b41c117c4141abcb9ed551c5271fcace56b'
REF = '9588135671432658dee4c1844545fdd815ecdf54'
RECEIPT_SHA = '6eb1fd4d3cfdef1de36123871d2e35fce51688ff32f8c5f58edbd9dc4884ba22'
FILES, RECEIPT = prior.FILES, prior.RECEIPT
N = prior.prior
ANCHORS = {'R0': 'P0', 'P4': 'P4'}
DOCS = Path(__file__).resolve().parents[1]/'docs'
REVIEW = {
    **prior.ROLLING['reference_git_blobs'],
    'third_party/GNN4ID/Data_preprocessing_CIC-IoT2023.ipynb': '22637af3de0d0a80f8a8951e95aa326a648c55df',
    'third_party/GNN4ID/Utility/Functions.py': '2abc33ec799b8c4629e5c03de8386d1c7028e8da',
    'docs/author_data_rebuild_20261019.md': '639937a4e76ed9ada88e8ad430094c8c261c77e6',
    'scripts/build_grouped_split.py': '5b08661786f9e9188ba4d9bfd7f4bb7a77d716f5',
}
IDENTIFIERS = ('src_ip', 'dst_ip', 'src_port', 'dst_port', 'capture_id', 'pcap_id', 'flow_id',
               'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms', 'rolling_members')


def configuration(rev):
    source = prior.configuration(BASE)
    check(sorted(i for x in r.PARTS.values() for i in x) == list(r.ALL)
          and r.COLUMNS['R0'] == prior.p.COLS['P0'] and r.COLUMNS['P4'] == prior.p.COLS['P4']
          and set(r.BLOCK['R6']) == set(r.ALL)-{66, 67}, 'Invalid rolling partition')
    return dict(source_commit=rev, protocol=LOCK, prior_source=BASE, prior_results=REF,
                prior_receipt_sha256=RECEIPT_SHA, sources=source['sources'], training_splits=N.SIZES,
                roles=source['roles'], column_names=source['column_names'], column_sha256=prior.COLUMN_SHA,
                flow_columns_zero_based={k: list(v) for k, v in r.COLUMNS.items()},
                block_columns_zero_based={k: list(v) for k, v in r.BLOCK.items()},
                readouts=list(r.ARMS), record_fields=['prediction', 'WebBased minus Recon'],
                overlap_order=list(r.GROUPS), overlap_bits=dict(A=1, B=2), historical=ANCHORS,
                same_rows='within original unit, same surviving IDs, relax additional conditions',
                primary='multi Flow equal-structure WebBased-Recon AUC, R6-R0 and P4-R6',
                contrasts=stats.DIFF, matches=list(stats.MATCHES), ridge=r.s.b.RIDGE, atol=r.TOL,
                tie_atol=r.s.TIE, rank_rtol=r.s.RANK_TOL, bootstrap=dict(seed=42, draws=stats.DRAWS,
                quantiles=[.025, .975], auc='structure', macro='receiver group', refit=False),
                train_only=True, formal_training=False, automatic_training=False, reference_blobs=REVIEW)


def check_sources(repo):
    blobs = subprocess.check_output(['git', 'rev-parse', *(BASE+':'+f for f in REVIEW)],
                                    cwd=repo, text=True).splitlines()
    check(blobs == list(REVIEW.values()), 'Source reference blob mismatch')


class TrainingScan(N.prior.trace.Graphs):
    """Audit only metadata key presence, never persist any identifying value."""
    def __init__(self, repo, rows):
        super().__init__(repo, rows)
        self.keys_seen = dict.fromkeys(IDENTIFIERS, 0)

    def load(self, row):
        graph = super().load(row)
        keys = set(graph.keys() if callable(graph.keys) else graph.keys)
        for field in IDENTIFIERS:
            self.keys_seen[field] += int(field in keys)
        return graph


def source_review(graphs):
    check(all(v['partition'] == 'train' for v in graphs.rows), 'Outside training')
    codes = [int(v['path'].startswith('data_test_')) for v in graphs.rows]
    audit = dict(checked_reference_blobs=REVIEW, reference=prior.ROLLING['reference'],
                 source_codes='0 and 1 are historical filename families in the CURRENT train partition',
                 file_counts=np.bincount(codes, minlength=2).tolist(),
                 graph_key_counts=graphs.keys_seen,
                 train_index_key_counts={f: sum(f in v for v in graphs.rows) for f in IDENTIFIERS},
                 capture_control_verified=False, historical_members_verified=False,
                 availability_verified=False, absence_of_leakage_verified=False,
                 status='source diagnosis only; exact membership, capture boundaries and time unavailable',
                 limitations=prior.ROLLING['unknown'])
    return codes, audit


def extract_anchor(out, group):
    exact = out['exact/'+group]
    off = out['off/'+group]
    check(all(exact[i][:2] == off[i][:2] for i in (0, 1)), 'P raw inputs diverge')
    return [exact[i][:3]+[off[i][2]] for i in (0, 1)]


def previous(repo):
    view = snapshot(repo, 'origin', REF, prior.OUT, FILES+[RECEIPT])
    check(sha(view.data(RECEIPT)) == RECEIPT_SHA, 'P receipt mismatch')
    seal, cfg, audit, summary = (view.json(k) for k in (RECEIPT, 'config.json', 'audit.json', 'summary.json'))
    expected = prior.configuration(BASE)
    expected['sources']['torch'] = cfg['sources']['torch']
    check(cfg == expected and seal['passed'] and seal['recomputed'] and seal['passes'] == 2
          and seal['source_commit'] == audit['source_commit'] == BASE
          and seal['protocol'] == audit['protocol'] == prior.LOCK and seal['prior_results'] == prior.REF
          and seal['sha256'] == {k: sha(view.data(k)) for k in FILES}
          and audit['files'] == {k: sha(view.data(k)) for k in FILES if k != 'audit.json'}
          and audit['passed'] and audit['prior_verified'] and audit['prior_predictions_checked'] == 223536
          and audit['train_graph_reads'] == audit['verified_columns'] == 107621
          and audit['ordered_forward_calls'] == audit['group_overlap'] == audit['model_updates']
          == audit['formal_predictions_changed'] == audit['validation_reads'] == audit['test_reads'] == 0
          and not audit['automatic_training'] and summary['class_order'] == LABELS, 'P source drift')
    compact = []
    with gzip.GzipFile(fileobj=io.BytesIO(view.data('held_train.jsonl.gz'))) as stream:
        for line in stream:
            row = json.loads(line)
            out = row.pop('out')
            row['anchor'] = {g: extract_anchor(out, a) for g, a in ANCHORS.items()} if row['windows'] else None
            compact.append(row)
    check(len(compact) == 21640 and N.scope_hash(compact) == audit['c_scope_sha256']
          and prior.donor_hash(compact) == audit['shape_donor_sha256'], 'Archived C binding')
    return audit, summary, compact


def load_cache(repo):
    audit, summary, archive = previous(repo)
    old, ref, _ = N.history.previous(repo)
    rows, n, meta = N.first.read_train(repo)
    check(old['metadata_sha256'] == audit['metadata_sha256'] == sha(meta.numpy().tobytes())
          and old['flow_sha256'] == audit['flow_sha256'] and ref['coverage']['all']['incomplete'] == 0
          and audit['cohort_sha256'] == N.first.inp.COHORT, 'Historical cohort or fingerprints')
    return old, ref, rows, n, meta, summary, archive


def c_hash(rows):
    fields = ('sample_id', 'group_id', 'label', 'windows', 'scope')
    return sha(json.dumps([[v[k] for k in fields] for v in rows], sort_keys=True, separators=(',', ':')).encode())


def support(inputs, n, meta, previous_summary, archive):
    ids, groups, labels, folds, _, plan = inputs[:6]
    counts = N.split_counts(np.asarray(labels), n.numpy(), folds.numpy())
    check(plan == previous_summary['splits'] and counts == previous_summary['coverage']
          and {k: plan[k]['n'] for k in N.SIZES} == N.SIZES, 'Split or coverage mismatch')
    keys = r.s.strata(meta, n, folds, torch.tensor(labels)[folds == 3].tolist())
    c = torch.where(folds == 4)[0].tolist()
    rows = [dict(sample_id=ids[i], group_id=groups[i], label=int(labels[i]), windows=int(n[i]),
                 scope=key, out={} if n[i] else None, overlap=[None]*len(r.GROUPS)) for i, key in zip(c, keys)]
    check(len(rows) == len(c) == len(archive) and c_hash(rows) == c_hash(archive)
          and stats.binding(rows) == plan['C']['ids_sha'], 'P C identity, length or time mismatch')
    return rows, counts


def cache_document(data):
    old, ref, inputs_raw, n, meta, previous_summary, archive = data
    complete = torch.ones_like(n, dtype=torch.bool)
    inputs = N.history.identity(inputs_raw, n, meta, complete, old, ref)
    records, counts = support(inputs, n, meta, previous_summary, archive)
    return dict(protocol=LOCK, prior_results=REF, prior_receipt_sha256=RECEIPT_SHA,
                prior_source=BASE, splits=inputs[5], train_rows=len(inputs_raw), train_edges=int(n.sum()),
                c_sha256=c_hash(records), C=counts['C'], constraints=stats.scope_counts(records, False),
                metadata_sha256=old['metadata_sha256'], flow_sha256_expected=old['flow_sha256'],
                note='Training cache only. Historical filename strata and graph checks need server inputs.',
                graph_reads=0, model_updates=0, diagnostic_fits=0, validation_reads=0, test_reads=0)


def replay_check(rows, old, group):
    actual = [v['out'][group] for v in rows]
    target = [v['anchor'][group] for v in old]
    wrong = sum(a != b for x, y in zip(actual, target) for a, b in zip(x[0], y[0]))
    error = float(np.abs(np.array([x[1] for x in actual])-np.array([x[1] for x in target])).max())
    check(len(actual) == len(target) and wrong == 0 and error <= r.TOL, 'P replay drift '+group)
    return dict(n=len(rows), predictions=len(rows)*len(r.ARMS), changed=wrong, max_abs_error=error)


def diagnose(flow, n, meta, folds, labels_b, records, archive):
    c = torch.where(folds == 4)[0]
    checks, designs = {k: {} for k in N.COUNTS}, {k: {} for k in N.COUNTS}
    for g in [*ANCHORS, *(k for k in r.GROUPS if k not in ANCHORS)]:
        overlap = r.overlap(flow, n, folds, g)
        check(len(records) == len(overlap), 'Overlap support')
        for v, flag in zip(records, overlap):
            v['overlap'][r.GROUPS.index(g)] = flag
        for part, single in [('multi', False), ('single', True)]:
            mask = n == 1 if single else n >= 2
            selected = torch.where(mask[c])[0]
            idx, scores, info = r.probe(flow, n, meta, folds, single, g, labels_b[mask[folds == 3]])
            check(torch.equal(idx, c[selected]) and (info['B'], info['C']) == N.COUNTS[part], 'Probe order')
            designs[part][g] = info
            rows = [records[i] for i in selected.tolist()]
            for v, pred, gap in zip(rows, scores.argmax(2).tolist(), (scores[:, :, 1]-scores[:, :, 3]).tolist()):
                v['out'][g] = [pred, gap]
            if g in ANCHORS:
                checks[part][g] = replay_check(rows, [archive[i] for i in selected.tolist()], g)
        print('Verified P readouts' if g in ANCHORS else 'Completed source diagnostics', g, flush=True)
    return checks, designs


def compute(repo, rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check_sources(repo)
    old, ref, rows, n, meta, summary_p, archive = load_cache(repo)
    graphs = TrainingScan(repo, rows)
    flow, complete, topology = N.first.original(graphs, n, meta)
    check(graphs.reads == len(rows) and complete.all() and topology == ref['relation_in_degrees']
          and sha(flow.numpy().tobytes()) == old['flow_sha256'], 'Train graph drift')
    verified = N.verify_columns(graphs.trace, flow, n)
    fields = prior.p.field_checks(flow)
    check(fields == summary_p['field_checks'], 'Column checks differ from P')
    codes, sources = source_review(graphs)
    inputs = N.history.identity(rows, n, meta, complete, old, ref)
    records, counts = support(inputs, n, meta, summary_p, archive)
    cache = json.loads((DOCS/(OUT+'_cache.json')).read_bytes())
    check(c_hash(records) == cache['c_sha256'] and stats.scope_counts(records, False) == cache['constraints'],
          'Cached pair support drift')
    folds = inputs[3]
    for row, i in zip(records, torch.where(folds == 4)[0].tolist()):
        row['file'] = codes[i]
    del graphs, summary_p
    print('Verified P sources, training graphs, scopes and time-matched support.', flush=True)
    checks, designs = diagnose(flow, n, meta, folds, torch.tensor(inputs[2])[folds == 3], records, archive)
    held = stats.summarize(records)
    check(held['coverage'] == counts['C'], 'C coverage')
    summary = dict(splits=inputs[5], class_order=LABELS, coverage=counts, original_fields=fields,
                   provenance=sources, rolling=r.rolling_checks(flow), replay=checks, designs=designs, held=held)
    files = {'config.json': dump(configuration(rev)), 'held_train.jsonl.gz': pack(records),
             'summary.json': dump(summary), 'report.md': stats.report(summary).encode()}
    files['audit.json'] = dump(dict(source_commit=rev, protocol=LOCK, prior_receipt_sha256=RECEIPT_SHA,
        passed=True, prior_verified=True, prior_predictions_checked=sum(
            a['predictions'] for t in checks.values() for a in t.values()),
        group_overlap=0, train_graph_reads=len(rows), verified_columns=verified,
        expectation_ridge_fits=sum(2*len(d['ABC']) for t in designs.values() for d in t.values()),
        diagnostic_ridge_fits=sum(len(d['designs']) for t in designs.values() for d in t.values()),
        flow_sha256=old['flow_sha256'], metadata_sha256=old['metadata_sha256'],
        c_sha256=c_hash(records), cohort_sha256=N.first.inp.COHORT,
        ordered_forward_calls=0, model_updates=0, formal_predictions_changed=0, validation_reads=0,
        test_reads=0, automatic_training=False, files={k: sha(v) for k, v in files.items()}))
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', type=Path)
    parser.add_argument('rev')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    content = compute(args.repo, args.rev)
    args.out.mkdir()
    for filename, payload in content.items():
        (args.out/filename).write_bytes(payload)
