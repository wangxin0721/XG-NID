"""Replay the pinned training reference before evaluating any per-position probe."""
import argparse
import hashlib
from pathlib import Path

import torch

import flow_behavior_preflight as v1
from dpti_replay import check, dump, snapshot, LABELS
from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from xgnid import flow_behavior as b
from xgnid import flow_edge_deviation as edge

LOCK = 'b367509b1d8a0197fd8f78f0bf79a6fa13e2a10d'
BASE = '6560e146b08b59877f8256a0ce623cb78ae65e82'
REF = 'd1ab4a709c58dab3ebf2db5e0ada752435002bb0'
FOLDER = 'flow_behavior_preflight_v1_y5ihoxfj'
RECEIPT = 'publication/github_audit.json'
RECEIPT_SHA = '47e8b9a0dbf90db91054d6bed6fb1ed02e1732d5246d8d869a6fc7e52a54f0dc'
OUT = 'flow_edge_deviation_v1'
FILES = ['config.json', 'held_train.jsonl.gz', 'summary.json', 'report.md', 'audit.json']


def configuration(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=BASE, prior_results=REF,
                prior_dir=FOLDER, prior_receipt_sha256=RECEIPT_SHA, dataset=v1.configuration(BASE),
                channels=list(edge.CHANNELS), profile_order=list(edge.SHAPES), probe_order=list(edge.ARMS),
                shape='within exact n, A-only centered ridge, fixed 128 tanh features + signed log Flow82',
                ridge=b.RIDGE, bootstrap=dict(groups='receiver', rng='numpy.default_rng', seed=42, draws=1000),
                atol=edge.TOL, descriptive_difference=edge.ACTIVE, train_only=True,
                repeated_training_holdout=True, automatic_training=False)


def previous(repo):
    view = snapshot(repo, 'origin', REF, FOLDER, v1.FILES + [RECEIPT])
    check(sha(view.data(RECEIPT)) == RECEIPT_SHA, 'Prior receipt changed')
    seal = view.json(RECEIPT)
    check(seal['passed'] and seal['recomputed'] and seal['source_commit'] == BASE
          and seal['protocol'] == v1.LOCK and seal['passes'] == 2
          and seal['test_reads'] == seal['model_updates'] == seal['validation_reads'] == 0
          and seal['sha256'] == {k: sha(view.data(k)) for k in v1.FILES}, 'Prior archive changed')
    cfg = view.json('config.json')
    # A change of runtime build is recorded. Cohort, transforms and held predictions must still match.
    check(cfg == dict(v1.configuration(BASE), torch=cfg['torch']), 'Prior configuration drift')
    audit, summary = view.json('audit.json'), view.json('summary.json')
    check(audit['passed'] and audit['group_overlap'] == audit['validation_reads'] == audit['test_reads'] == 0
          and audit['train_graph_reads'] == 107621 and audit['model_updates'] == 0
          and audit['cohort_sha256'] == v1.inp.COHORT and audit['source_commit'] == BASE, 'Prior audit')
    held = view.rows('held_train.jsonl.gz')
    check(len(held) == 21640 and sum(x['donor'] is not None for x in held) == 13432, 'Prior C counts')
    return audit, summary, held


def identity(rows, n, meta, complete, audit, summary):
    ids, groups, labels = zip(*rows)
    folds, mapping, plan = edge.partition(ids, groups, n, complete)
    check(sha(meta.numpy().tobytes()) == audit['metadata_sha256'] and plan == summary['plan']['splits']
          and plan['B']['matched'] == 13169 and plan['C']['matched'] == 13432, 'Metadata or split drift')
    actual, null, valid = b.behavior(meta, n, complete)
    check(v1.full_coverage(n, complete, labels, actual-null) == summary['coverage'], 'Prior coverage')
    return ids, groups, labels, folds, mapping, plan, actual, null, valid


def cache_check(repo):
    """Offline structural check. No new fits or raw graphs. All chains were complete in v1."""
    audit, summary, held = previous(repo)
    rows, n, meta = v1.read_train(repo)
    check(summary['coverage']['all']['incomplete'] == 0, 'Incomplete chains need raw graphs')
    complete = torch.ones_like(n, dtype=torch.bool)
    ids, groups, labels, folds, mapping, plan, actual, null, valid = identity(
        rows, n, meta, complete, audit, summary)
    ix = torch.where(folds == 4)[0].tolist()
    check(all((ids[i], groups[i], labels[i], int(n[i]), ids[int(mapping[i])] if mapping[i] >= 0 else None)
              == (r['sample_id'], r['group_id'], r['label'], r['windows'], r['donor'])
              for i, r in zip(ix, held)), 'Archived C row misalignment')
    gaps = torch.zeros_like(actual)
    errors = {}
    for size, idx, block in edge.blocks(meta, n, complete):
        for k, offset, observed, expected in edge.channels(block):
            check(observed.shape[1] + offset == size, 'Position mask')
            edge.record_max(errors, 'observed', observed.mean(1) - actual[idx, k])
            edge.record_max(errors, 'reference', expected.mean(1) - null[idx, k])
            x = observed - expected
            edge.record_max(errors, 'signed', x.mean(1) - (actual-null)[idx, k])
            gaps[idx, k] = x.abs().mean(1) - x.mean(1).abs()
    check(float(gaps.min()) >= -edge.TOL, 'Negative absolute gap')
    mask = gaps > edge.ACTIVE
    return dict(prior_results=REF, source=BASE, training_rows=len(rows), forward_edges=int(n.sum()),
                held_ids_aligned=len(ix), group_overlap=0, prior_coverage_checked=True,
                max_abs_error=errors, atol=edge.TOL, channels=list(edge.CHANNELS),
                eligible=valid.sum(0).tolist(), descriptive_difference=edge.ACTIVE,
                raw_local_amplitude_gt_absolute_mean=mask.sum(0).tolist(),
                any_channel=int(mask.any(1).sum()),
                near_zero_mean_but_local=(((actual-null).abs() <= edge.ACTIVE) & mask).sum(0).tolist(),
                raw_graph_reads=0, fitted_probes=0, ordered_updates=0, validation_reads=0, test_reads=0)


def replay_reference(flow, n, complete, inputs, archived, columns):
    ids, groups, labels, folds, mapping, plan, actual, null, valid = inputs
    target = actual - null
    mu, length, one, missing, selected = b.fit_behavior(flow, n, target, valid, folds)
    check(selected == columns, 'Prior reference columns')
    matched = mapping >= 0
    fit, evaluate = (folds == 3) & matched, (folds == 4) & matched
    wrong = torch.zeros_like(mu)
    wrong[matched] = mu[mapping[matched]]
    y = torch.as_tensor(labels)[fit]
    pred = b.classify(flow.sign() * flow.abs().log1p(), n, valid, null, target, mu,
                      length, wrong, fit, evaluate, y)
    held_ix = torch.where(folds == 4)[0].tolist()
    check(len(archived) == len(held_ix), 'Prior C count')
    hashes = [hashlib.sha256(row.tobytes()).digest() for row in flow.contiguous().numpy()]
    known = {h for h, f in zip(hashes, folds.tolist()) if f < 4}
    predictions = iter(pred.tolist())
    errors = {}
    refs = dict(observed=actual, null=null, expected=mu, length=length, column=one, wrong=wrong)
    for i, row in zip(held_ix, archived):
        j = int(mapping[i])
        expected = dict(zip(b.PROBES, next(predictions))) if j >= 0 else None
        check((ids[i], groups[i], labels[i], int(n[i]), bool(complete[i]), hashes[i] in known,
               ids[j] if j >= 0 else None, missing[i].tolist(), expected) ==
              tuple(row[key] for key in ('sample_id', 'group_id', 'label', 'windows', 'complete',
                                         'seen', 'donor', 'missing', 'pred')), 'Prior C row or prediction drift')
    for name, matrix in refs.items():
        if name == 'wrong':
            ix, values = evaluate, [row[name] for row in archived if row['donor']]
        else:
            ix, values = folds == 4, [row[name] for row in archived]
        original = torch.tensor([[float('nan') if v is None else v for v in row] for row in values],
                                dtype=torch.float64)
        check(torch.equal(original.isnan(), ~valid[ix]), 'Prior eligibility mask')
        edge.record_max(errors, name, matrix[ix] - original.nan_to_num())
    return mu, length, fit, evaluate, y, errors


def diagnose(flow, n, meta, complete, inputs, archived, columns):
    ids, groups, labels, folds, mapping, plan, actual, null, valid = inputs
    mu, length, fit, evaluate, y, errors = replay_reference(flow, n, complete, inputs, archived, columns)
    print('Reproduced prior assignment, three expectations and six probes', flush=True)
    amp, mse, changed, checks = edge.edge_statistics(
        flow, n, meta, complete, folds, mapping, actual, null, mu, length, valid)
    pred = edge.probes(flow, n, valid, null, actual-null, mu, amp, fit, evaluate, y)
    out, predictions = [], iter(pred.tolist())
    for i, row in zip(torch.where(folds == 4)[0].tolist(), archived):
        record = {k: row[k] for k in ('sample_id', 'group_id', 'label', 'complete', 'windows', 'donor', 'seen')}
        record.update(pred=None, values=None)
        if row['donor'] is not None:
            p = dict(zip(edge.ARMS, next(predictions)))
            check(p['global'] == row['pred']['aligned'], 'Global probe fails prior reproduction')
            record.update(pred=p, values=[
                dict(mse=mse[i, k].tolist(), amplitude=amp[i, k].tolist(), changed=changed[i, k].tolist())
                if ok else None for k, ok in enumerate(valid[i].tolist())])
        out.append(record)
    check(next(predictions, None) is None and len(out) == plan['C']['n'], 'New C prediction alignment')
    checks.update(first_stage_max_abs_error=errors, first_stage_probes_matched=6, global_probe_reproduced=True)
    return out, checks


def compute(repo, rev):
    from flow_edge_diagnostics import summarize, report
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit, reference, held = previous(repo)
    rows, n, meta = v1.read_train(repo)
    graphs = v1.inp.TrainingGraphs(repo, rows)
    flow, complete, topology = v1.original(graphs, n, meta)
    check(sha(flow.numpy().tobytes()) == audit['flow_sha256'] and
          topology == reference['relation_in_degrees'], 'Raw Flow82 or topology drift')
    inputs = identity(rows, n, meta, complete, audit, reference)
    records, checks = diagnose(flow, n, meta, complete, inputs, held, reference['plan']['single_columns'])
    print('Computing paired training diagnostics and receiver-group intervals', flush=True)
    summary = dict(splits=inputs[5], relation_in_degrees=topology, structure=checks, held=summarize(records))
    files = {'config.json': dump(configuration(rev)), 'held_train.jsonl.gz': pack(records),
             'summary.json': dump(summary), 'report.md': report(summary).encode('utf-8')}
    receipt = dict(passed=True, source_commit=rev, protocol=LOCK, train_graph_reads=graphs.reads,
                   flow_sha256=audit['flow_sha256'], metadata_sha256=audit['metadata_sha256'],
                   prior_receipt_sha256=RECEIPT_SHA, prior_reproduced=True, group_overlap=0,
                   position_ridge_fits=len(checks['position_fits']), probe_fits=len(edge.ARMS),
                   validation_reads=0, test_reads=0, ordered_forward_calls=0, formal_predictions_changed=0,
                   model_updates=0, automatic_training=False, files={k: sha(v) for k, v in files.items()})
    files['audit.json'] = dump(receipt)
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', type=Path)
    parser.add_argument('rev')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = compute(args.repo, args.rev)
    args.out.mkdir()
    for key, value in result.items():
        (args.out / key).write_bytes(value)
