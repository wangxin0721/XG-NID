"""S0-S6. Bind R and the original train graphs before reading any new content results."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess

import torch

from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import LABELS, check, dump, snapshot
import flow_rolling_source_preflight as R
import packet_content_stats as stats
from xgnid import packet_content as p
from xgnid.model import FLOW_TO_PACKET

OUT = 'packet_content_preflight_v1'
LOCK = 'eb922fef98b8a143690c0130c270797220f1f423'
BASE = '8daefbf1c3266b6264ef17d97100269c96fe02ae'
REF = '7829f052ca82100e2ad46c65ee73bdc00550dcba'
RECEIPT_SHA = 'aa3ed2b11468d8d990b34e3da9371046204a912099c0324e613c7cfb1de759eb'
FILES, RECEIPT = R.FILES, R.RECEIPT
ORIGINAL = 'third_party/GNN4ID/Utility/Feature_extractor_flow_packet_combined.py'
EXTRACTOR = '5600be95c3df9f2a3ebe7f6812ea2e534664b7f8'
SPLITS = {'multi': tuple(range(2, 20)), 'single': (1,)}
DOCS = Path(__file__).resolve().parents[1]/'docs'


def configuration(rev):
    source = R.configuration(BASE)
    return dict(source_commit=rev, protocol=LOCK, prior_source=BASE, prior_results=REF,
                prior_receipt_sha256=RECEIPT_SHA, sources=source['sources'], training_splits=R.N.SIZES,
                extractor_blob=EXTRACTOR, graph_builder_blob=R.REVIEW['third_party/GNN4ID/Utility/Functions.py'],
                roles=source['roles'], column_names=source['column_names'], column_sha256=source['column_sha256'],
                flow_columns_zero_based={k: list(v) for k, v in p.COLUMNS.items()},
                primary='clean multi', arms=list(p.ARMS), fitted=list(p.TRAINED),
                controls=dict(S3='fixed S2, same clean F and exact layout, C-only, unmatched null',
                              swap='fixed S5, wrong expectation only in cross term'),
                seen=['sequence', 'any_packet', 'directional_histogram'], seen_bits=dict(A=1, B=2),
                packet='upper nibble frequencies, per nonempty packet, averaged by direction, cap 1500',
                packet_layout=['direction', 'log1p IP', 'log1p transport', 'log1p payload', 'nonempty'],
                contrasts=stats.COMPARISONS, matched=stats.MATCHED, ridge=p.s.b.RIDGE,
                tie_atol=p.s.TIE, change_atol=p.TOL, rank_rtol=p.s.RANK_TOL,
                bootstrap=dict(seed=42, draws=stats.DRAWS, quantiles=[.025,.975],
                               auc='stratum', macro='receiver group', refit=False),
                train_only=True, formal_training=False, automatic_training=False)


def previous(repo):
    view = snapshot(repo, 'origin', REF, R.OUT, FILES+[RECEIPT])
    check(sha(view.data(RECEIPT)) == RECEIPT_SHA, 'R receipt mismatch')
    seal, cfg, audit, summary = (view.json(k) for k in (RECEIPT, 'config.json', 'audit.json', 'summary.json'))
    expected = R.configuration(BASE)
    expected['sources']['torch'] = cfg['sources']['torch']
    check(cfg == expected and seal['passed'] and seal['recomputed'] and seal['passes'] == 2
          and seal['source_commit'] == audit['source_commit'] == BASE
          and seal['protocol'] == audit['protocol'] == R.LOCK and seal['prior_results'] == R.REF
          and seal['sha256'] == {k: sha(view.data(k)) for k in FILES}
          and audit['files'] == {k: sha(view.data(k)) for k in FILES if k != 'audit.json'}
          and audit['passed'] and audit['prior_verified'] and audit['prior_predictions_checked'] == 149024
          and audit['train_graph_reads'] == audit['verified_columns'] == 107621
          and audit['ordered_forward_calls'] == audit['group_overlap'] == audit['model_updates']
          == audit['formal_predictions_changed'] == audit['validation_reads'] == audit['test_reads'] == 0
          and not audit['automatic_training'] and summary['class_order'] == LABELS, 'R provenance drift')
    archived = []
    for line in gzip.decompress(view.data('held_train.jsonl.gz')).splitlines():
        row = json.loads(line)
        values = row.pop('out')
        row['anchor'] = {g: values[g] for g in R.ANCHORS} if values else None
        archived.append(row)
    check(R.c_hash(archived) == audit['c_sha256'], 'R C order mismatch')
    return audit, summary, archived


def load_cache(repo):
    R.check_sources(repo)
    blob = subprocess.check_output(['git', 'rev-parse', BASE+':'+ORIGINAL], cwd=repo, text=True).strip()
    check(blob == EXTRACTOR, 'Unexpected reference extractor')
    audit, summary, archived = previous(repo)
    old, ref, _ = R.N.history.previous(repo)
    raw, n, meta = R.N.first.read_train(repo)
    check(audit['flow_sha256'] == old['flow_sha256'] and audit['metadata_sha256'] == old['metadata_sha256']
          and old['metadata_sha256'] == sha(meta.numpy().tobytes()) and ref['coverage']['all']['incomplete'] == 0
          and audit['cohort_sha256'] == R.N.first.inp.COHORT, 'Train cache identity')
    return old, ref, raw, n, meta, summary, archived


def cache_document(data):
    binding = R.cache_document(data)
    locked = json.loads((DOCS/(R.OUT+'_cache.json')).read_bytes())
    check(binding == locked, 'R cache binding mismatch')
    return dict(protocol=LOCK, prior_source=BASE, prior_results=REF, prior_receipt_sha256=RECEIPT_SHA,
                c_sha256=binding['c_sha256'], splits=binding['splits'], C=binding['C'],
                train_rows=binding['train_rows'], train_edges=binding['train_edges'],
                flow_sha256_expected=binding['flow_sha256_expected'], metadata_sha256=binding['metadata_sha256'],
                graph_reads=0, diagnostic_fits=0, model_updates=0, validation_reads=0, test_reads=0,
                note='Training IDs and archived R support only. Payloads and joint strata need server graphs.')


class TrainingScan(R.TrainingScan):
    def __init__(self, repo, rows):
        super().__init__(repo, rows)
        self.content = p.PacketBlocks(len(rows))

    def load(self, row):
        graph = super().load(row)
        box = graph[FLOW_TO_PACKET]
        self.content.add(graph['packet'].x.numpy(), box.edge_index.numpy(), box.edge_attr.numpy())
        return graph


def replay(flow, n, meta, folds, y_b, archived):
    c = torch.where(folds == 4)[0]
    checks = {}
    for part in SPLITS:
        single = part == 'single'
        use = n == 1 if single else n >= 2
        held = torch.where(use[c])[0]
        old = [archived[i] for i in held.tolist()]
        checks[part] = {}
        for g in R.ANCHORS:
            idx, score, z = R.r.probe(flow, n, meta, folds, single, g, y_b[use[folds == 3]])
            check(torch.equal(idx, c[held]) and (z['B'], z['C']) == R.N.COUNTS[part], 'R probe population')
            actual = [dict(out={g: [v, m]}) for v, m in zip(score.argmax(2).tolist(),
                                                        (score[:, :, 1]-score[:, :, 3]).tolist())]
            checks[part][g] = R.replay_check(actual, old, g)
    return checks


def diagnose(flow, blocks, n, folds, mapping, y_b, records):
    c = torch.where(folds == 4)[0]
    exchange = torch.full_like(n, -1)
    local = p.rotate(records)
    ok = local >= 0
    exchange[c[ok]] = c[local[ok]]
    where_c = torch.full_like(n, -1)
    where_c[c] = torch.arange(len(c))
    for j, row in enumerate(records):
        row['exchange'] = records[int(local[j])]['sample_id'] if ok[j] else None
        row['donor'] = records[int(where_c[mapping[c[j]]])]['sample_id'] if row['windows'] else None
    designs = {}
    for part, lengths in SPLITS.items():
        use = (n == 1) if part == 'single' else (n >= 2)
        expected = c[use[c]]
        designs[part] = {}
        for mode in p.COLUMNS:
            idx, score, flags, info = p.probe(flow, blocks, n, folds, lengths, mode, y_b[use[folds == 3]],
                                               mapping, exchange)
            check(torch.equal(idx, expected) and (info['B'], info['C']) == R.N.COUNTS[part], 'S support drift')
            designs[part][mode] = info
            pred, margin = score.argmax(2).tolist(), (score[:, :, 1]-score[:, :, 3]).tolist()
            for j, ps, ms, (a, b, d, key) in zip(where_c[idx].tolist(), pred, margin, flags):
                if records[j]['exchange'] is None:
                    ps[3] = ms[3] = None
                records[j]['out'][mode] = dict(pred=ps, margin=ms, changed_P=a, changed_cross=b,
                                                changed_u=d, u=key)
            print('Closed-form S diagnostics', part, mode, 'C', len(idx), flush=True)
    return designs


def compute(repo, rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_cache(repo)
    check(cache_document(data) == json.loads((DOCS/(OUT+'_cache.json')).read_bytes()), 'S cache drift')
    old, ref, rows, n, meta, previous_summary, archived = data
    graphs = TrainingScan(repo, rows)
    flow, complete, topology = R.N.first.original(graphs, n, meta)
    check(graphs.reads == len(rows) and complete.all() and topology == ref['relation_in_degrees']
          and sha(flow.numpy().tobytes()) == old['flow_sha256'], 'Training graph drift')
    verified = R.N.verify_columns(graphs.trace, flow, n)
    codes, audit = R.source_review(graphs)
    check(audit == previous_summary['provenance'] and R.prior.p.field_checks(flow) == previous_summary['original_fields'],
          'Original fields drift')
    inputs = R.N.history.identity(rows, n, meta, complete, old, ref)
    records, counts = R.support(inputs, n, meta, previous_summary, archived)
    folds = inputs[3]
    c = torch.where(folds == 4)[0]
    check([codes[i] for i in c.tolist()] == [v['file'] for v in archived], 'R historical source code')
    y_b = torch.as_tensor(inputs[2])[folds == 3]
    print('Replaying R0 and P4 before any S readouts.', flush=True)
    history = replay(flow, n, meta, folds, y_b, archived)
    print('R predictions and margins reproduced. Checking payload support.', flush=True)
    blocks = graphs.content.tensors(n)
    packets = dict(graphs.content.count)
    keys = graphs.content.keys(flow, n, folds)
    for v, key, prev in zip(records, keys, archived):
        v.pop('overlap')
        v.update(key, file=prev['file'])
    del graphs, data, archived, previous_summary, keys
    mapping = p.s.partners(inputs[0], inputs[1], n, folds)
    check(torch.equal(torch.where(n == 1, -1, mapping), inputs[4]), 'Multi-window S6 donor drift')
    designs = diagnose(flow, blocks, n, folds, mapping, y_b, records)
    print('Recounting C content swaps and fixed-stratum comparisons.', flush=True)
    held = stats.summarize(records)
    check(held['coverage'] == counts['C'], 'Coverage mismatch')
    summary = dict(splits=inputs[5], class_order=LABELS, coverage=counts, packets=packets,
                   replay=history, designs=designs, held=held)
    files = {'config.json': dump(configuration(rev)), 'held_train.jsonl.gz': pack(records),
             'summary.json': dump(summary), 'report.md': stats.report(summary).encode()}
    files['audit.json'] = dump(dict(source_commit=rev, protocol=LOCK, prior_receipt_sha256=RECEIPT_SHA,
        passed=True, prior_verified=True, prior_predictions_checked=sum(
            v['predictions'] for h in history.values() for v in h.values()),
        group_overlap=0, train_graph_reads=len(rows), verified_columns=verified,
        expectation_ridge_fits=sum(int(v['active']) for t in designs.values() for z in t.values()
                                  for items in z['estimates'].values() for v in items),
        diagnostic_ridge_fits=sum(len(z['designs']) for t in designs.values() for z in t.values()),
        flow_sha256=old['flow_sha256'], metadata_sha256=old['metadata_sha256'],
        c_sha256=R.c_hash(records), cohort_sha256=R.N.first.inp.COHORT,
        ordered_forward_calls=0, model_updates=0, formal_predictions_changed=0, validation_reads=0,
        test_reads=0, automatic_training=False, files={k:sha(v) for k, v in files.items()}))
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
