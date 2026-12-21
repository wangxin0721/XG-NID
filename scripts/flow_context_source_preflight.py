"""P0-P6. Only the pinned train archive and original training graphs are allowed."""
import argparse
import json
from pathlib import Path

import torch

from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import LABELS, check, dump, snapshot
import flow_context_source_stats as stats
import flow_structure_preflight as prior
from xgnid import flow_context_source as p

OUT = 'flow_context_source_preflight_v1'
LOCK = 'b25acffd728697bdb18447e60764848e81ba2c32'
BASE = 'dbb3439423f8cdde95713b1511f1caf181c9ff77'
REF = 'b1f020966b8e6223fccdf18b2f32c160912b6609'
RECEIPT_SHA = 'c8bdbd267e39aee8dc3596f9a46149abfac85ec72464f3795c4fe88eb323b3f9'
COLUMN_SHA = '76c91ddb6f8e68e129f445e22ad861f124179dcfcf087949d4be2e695873da58'
FILES, RECEIPT = prior.FILES, prior.RECEIPT
DOCS = Path(__file__).resolve().parents[1]/'docs'
ANCHORS = {'exact/P0': 'exact', 'off/P0': 'off', 'exact/P6': 'full'}
LINKS = ('sample_id', 'group_id', 'label', 'windows', 'scope', 'donor')
ROLLING = dict(
    source_commit=BASE,
    reference_git_blobs={'third_party/GNN4ID/Utility/Additional_Features.py':
                         'fad9e03c3c16ea3543573c70a8a93faff9d1651a',
                         'third_party/GNN4ID/GNN4ID.ipynb': '46772f5f2b2ae9d0079f278051dbef6a0bb092d3',
                         'docs/r0_graph_rebuild_evidence_20261019.json':
                         'bce22e2efc49e30f1c8832ae32a3f3e0908cc2db'},
    reference='per CSV, order by bidirectional_first_seen_ms, src/dst pair or dst, last 350 incl self',
    uses_target_label_in_reference=False, split_key_in_reference=False,
    unknown=['historical preprocessing version', 'actual window members', 'order of ties',
             'availability at decision', 'cross-partition overlap', 'capture and file proxies'],
    restricted_to_source_diagnosis=['P4', 'P6'])


def configuration(rev):
    names = json.loads((DOCS/(OUT+'_columns.json')).read_bytes())
    check(len(names) == len(set(names)) == 82 and sha('|'.join(names).encode()) == COLUMN_SHA
          and sorted(p.BASE+p.REST) == list(range(82)), 'Flow column dictionary drift')
    return dict(source_commit=rev, protocol=LOCK, prior_results=REF, prior_source=BASE,
                prior_receipt_sha256=RECEIPT_SHA, sources=prior.configuration(BASE)['sources'],
                train_only=True, formal_training=False, automatic_training=False,
                training_splits=prior.SIZES, probe_sizes_B_C={k: list(v) for k, v in prior.COUNTS.items()},
                roles=dict(A='expectation within length, no labels', B='linear diagnostic readouts',
                           C='reused training holdout, descriptive only'),
                column_names=names, column_sha256=COLUMN_SHA, rolling_review=ROLLING,
                flow_columns_zero_based={k: list(v) for k, v in p.COLS.items()},
                block_columns_zero_based={k: list(v) for k, v in p.BLOCK.items()},
                arms=list(p.ARMS), primary='exact multi N3 vs P0, W/R structure-balanced AUC',
                fields=['predictions', 'WebBased minus Recon', 'MSE by donor and channel', 'changed_mu'],
                errors=list(p.ERRORS), channels=list(p.CHANNELS), off_excludes='Packet time only',
                changed_mu_order=list(p.ERRORS[2:]), exposures=list(p.TIMES), anchors=ANCHORS,
                donors='Len: prior donor. Shape: C-only, cross-group rotation within non-time structure.',
                intervention='N5 fixed, replace expectation in centered interaction only',
                receiver_scope='Shape missing => null. Compare Len and Shape on same matched support.',
                cell_bits=dict(raw_equal=4, expectation_close=2, margin_tied=1),
                ridge=p.s.b.RIDGE, rank_rtol=p.s.RANK_TOL, tie_atol=p.s.TIE, atol=p.TOL,
                bootstrap=dict(seed=42, draws=stats.DRAWS, macro='receiver group', auc='structure',
                               refit=False, quantiles=[.025, .975]))


def previous(repo):
    view = snapshot(repo, 'origin', REF, prior.OUT, FILES+[RECEIPT])
    check(sha(view.data(RECEIPT)) == RECEIPT_SHA, 'N receipt hash drift')
    cfg, audit, summary, seal = (view.json(k) for k in ('config.json', 'audit.json', 'summary.json', RECEIPT))
    expected = prior.configuration(BASE)
    expected['sources']['torch'] = cfg['sources']['torch']
    check(cfg == expected and seal['source_commit'] == audit['source_commit'] == BASE
          and seal['protocol'] == audit['protocol'] == prior.LOCK and seal['passes'] == 2
          and seal['passed'] and seal['recomputed'] and audit['prior_verified'] and audit['passed']
          and seal['sha256'] == {k: sha(view.data(k)) for k in FILES}
          and audit['files'] == {k: sha(view.data(k)) for k in FILES if k != 'audit.json'}
          and audit['train_graph_reads'] == audit['verified_columns'] == 107621
          and audit['cohort_sha256'] == prior.first.inp.COHORT and audit['same_length_permutation']
          and audit['group_overlap'] == audit['ordered_forward_calls'] == audit['model_updates']
          == audit['validation_reads'] == audit['test_reads'] == audit['formal_predictions_changed'] == 0
          and not audit['automatic_training'] and summary['class_order'] == LABELS, 'N provenance drift')
    archive = view.rows('held_train.jsonl.gz')
    check(prior.stats.validate(archive) == summary['coverage']['C']
          and prior.scope_hash(archive) == audit['c_scope_sha256'], 'N records or structural keys drift')
    return audit, summary, archive


def load_cache(repo):
    audit, summary, archive = previous(repo)
    inputs = prior.load_cache(repo)
    check(all(inputs[0][k] == audit[k] for k in ('metadata_sha256', 'flow_sha256'))
          and len(inputs[5]) == 107621 and int(inputs[6].sum()) == 1063099,
          'N source or train size drift')
    return inputs, summary, archive


def donor_hash(records):
    mat = [[r['sample_id'], r['shape_donor']] for r in records]
    return sha(json.dumps(mat, separators=(',', ':')).encode())


def support(inputs, n, meta, complete, estimates, result_l, archive_l, result_n, archive_n):
    mapping, records, counts = prior.support(inputs, n, meta, complete, estimates, result_l, archive_l)
    check(result_n['splits'] == inputs[5] and counts == result_n['coverage']
          and len(records) == len(archive_n)
          and all(a[k] == b[k] for a, b in zip(records, archive_n) for k in LINKS),
          'N order, label, donor or scope mismatch')
    local = stats.rotation(records)
    held = torch.where(inputs[3] == 4)[0]
    shape = torch.full_like(n, -1)
    valid = local >= 0
    shape[held[valid]] = held[local[valid]]
    for r, d in zip(records, local.tolist()):
        del r['pred'], r['margin']
        r['shape_donor'] = records[d]['sample_id'] if d >= 0 else None
        r['out'] = {} if r['windows'] else None
    return mapping, shape, records, counts


def historical_check(archive, indices, reference, predictions, gaps):
    expected = torch.tensor([archive[i]['pred'][reference][3:7] for i in indices])
    old = torch.tensor([archive[i]['margin'][reference][3:7] for i in indices], dtype=torch.double)
    changed = int((predictions[:, 2:6] != expected).sum())
    error = float((gaps[:, 2:6]-old).abs().max())
    check(changed == 0 and error <= p.TOL, 'N prediction or margin replay failed '+reference)
    return dict(reference=reference, rows=len(indices), predictions=expected.numel(),
                changed=changed, max_abs_error=error, atol=p.TOL)


def diagnose(flow, n, meta, folds, mapping, shape, labels_b, records, archive):
    check(flow.shape == (len(n), 82) and len(labels_b) == int((folds == 3).sum()), 'Source or B targets')
    held = torch.where(folds == 4)[0]
    blocks = list(ANCHORS)+[m+'/'+g for m in p.TIMES for g in p.COLS if m+'/'+g not in ANCHORS]
    designs, replay, cells = ({k: {} for k in prior.COUNTS} for _ in range(3))
    for name in blocks:
        mode, group = name.split('/')
        for part, single in (('multi', False), ('single', True)):
            use = n == 1 if single else n >= 2
            selected = torch.where(use[held])[0]
            target = labels_b[use[folds == 3]]
            idx, scores, tech, raw, mu, err, change = p.probe(
                flow, n, meta, folds, mapping, shape, single, mode, group, target)
            check(torch.equal(idx, held[selected]), 'C order drift')
            pred, margin = scores.argmax(2), scores[:, :, 1]-scores[:, :, 3]
            which = selected.tolist()
            if name in ANCHORS:
                replay[part][name] = historical_check(archive, which, ANCHORS[name], pred, margin)
            designs[part][name] = dict(B=len(target), C=len(idx), designs=tech)
            rows = [records[i] for i in which]
            cells[part][name] = p.collisions(rows, raw, mu, margin[:, 2])
            for r, *arrays in zip(rows, pred.tolist(), margin.tolist(), err.tolist(), change.tolist()):
                if r['shape_donor'] is None:
                    for values in arrays:
                        values[-1] = None
                r['out'][name] = arrays
        print('Historical replay OK' if name in ANCHORS else 'Closed-form probes complete', name, flush=True)
    return designs, replay, cells


def compute(repo, rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, summary_n, archive_n = load_cache(repo)
    old, ref, estimates, summary_l, archive_l, rows, n, meta = data
    graphs = prior.prior.trace.Graphs(repo, rows)
    flow, complete, topology = prior.first.original(graphs, n, meta)
    check(graphs.reads == len(rows) and sha(flow.numpy().tobytes()) == old['flow_sha256']
          and topology == ref['relation_in_degrees'], 'Original training graph drift')
    verified = prior.verify_columns(graphs.trace, flow, n)
    fields = p.field_checks(flow)
    inputs = prior.history.identity(rows, n, meta, complete, old, ref)
    mapping, shape, records, counts = support(inputs, n, meta, complete, estimates, summary_l,
                                              archive_l, summary_n, archive_n)
    cache = json.loads((DOCS/(OUT+'_cache.json')).read_bytes())
    check(prior.scope_hash(records) == cache['c_scope_sha256']
          and donor_hash(records) == cache['shape_donor_sha256'], 'Cached C scope or shape donor mismatch')
    del data, estimates, archive_l, graphs, summary_l, summary_n
    print('Train identities, N lineage, original graphs, source and donor bindings checked.', flush=True)
    folds = inputs[3]
    tech, replay, cells = diagnose(flow, n, meta, folds, mapping, shape, torch.tensor(inputs[2])[folds == 3],
                                   records, archive_n)
    del archive_n
    print('Recounting C diagnostics and matched counterfactuals.', flush=True)
    held = stats.summarize(records, cells)
    check(held['coverage'] == counts['C'], 'C recount')
    summary = dict(splits=inputs[5], class_order=LABELS, coverage=counts, field_checks=fields,
                   rolling_review=ROLLING, designs=tech, replay=replay, collisions=cells, held=held)
    files = {'config.json': dump(configuration(rev)), 'held_train.jsonl.gz': pack(records),
             'summary.json': dump(summary), 'report.md': stats.report(summary).encode()}
    files['audit.json'] = dump(dict(source_commit=rev, protocol=LOCK, prior_receipt_sha256=RECEIPT_SHA,
        prior_verified=True, passed=True, train_graph_reads=len(rows), verified_columns=verified,
        flow_sha256=old['flow_sha256'], metadata_sha256=old['metadata_sha256'], column_sha256=COLUMN_SHA,
        cohort_sha256=prior.first.inp.COHORT, group_overlap=0, same_length_permutation=True,
        c_scope_sha256=prior.scope_hash(records), shape_donor_sha256=donor_hash(records),
        matched_shape=int((shape >= 0).sum()), prior_predictions_checked=sum(
            v['predictions'] for part in replay.values() for v in part.values()),
        expectation_ridge_fits=len(p.TIMES)*len(p.COLS)*int(n.max()),
        diagnostic_ridge_fits=sum(len(v['designs']) for part in tech.values() for v in part.values()),
        n5_coefficient_rechecks=sum(map(len, tech.values())),
        ordered_forward_calls=0, model_updates=0, formal_predictions_changed=0, validation_reads=0,
        test_reads=0, automatic_training=False, files={name: sha(data) for name, data in files.items()}))
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', type=Path)
    parser.add_argument('rev')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    payload = compute(args.repo, args.rev)
    args.out.mkdir()
    for filename, content in payload.items():
        (args.out/filename).write_bytes(content)
