"""Train-only N0-N6, bound to the full L receipt and original train graph order."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import flow_first_edge_preflight as prior
import flow_structure_stats as stats
import launch_flow_first_edge_preflight as prior_launch
from conditional_pair_inputs import sha
from conditional_pair_preflight import pack
from dpti_replay import check, dump, snapshot, LABELS
from xgnid import flow_structure as s

OUT = 'flow_structure_preflight_v1'
LOCK = '4eef71df75f9cc1428c56645c1c9bce4a12e9cb7'
BASE = '41f95b2506b3980b998d1ad878ba545c4cb5e94e'
REF = '9655fbaa3676ec0e56469a0f2a223f3f22430a64'
RECEIPT_SHA = '13cca6d7bd9ae2ce4305764f9131e53d3be6ba0c8d38ad61f1ec6beebb75f38a'
FILES, RECEIPT = prior.FILES, prior.RECEIPT
SIZES = dict(A=64658, B=21323, C=21640)
COUNTS = dict(multi=(13169, 13432), single=(5112, 5196))
first, history = prior.first, prior.history


def configuration(rev):
    inherited = first.configuration(BASE)
    sources = {k: inherited[k] for k in ('seed', 'split', 'classes', 'cohort', 'manifest', 'train_ref',
               'group_ref', 'inputs', 'partitions', 'torch', 'precision', 'threads', 'fold')}
    return dict(source_commit=rev, protocol=LOCK, prior_results=REF, prior_source=BASE,
                prior_receipt_sha256=RECEIPT_SHA, first_results=history.REF,
                first_receipt_sha256=history.RECEIPT_SHA, sources=sources,
                roles=dict(A='unlabelled expectation by length', B='ridge probes and length vote',
                           C='repeated descriptive holdout'), training_splits=SIZES,
                probe_sizes_B_C={k: list(v) for k, v in COUNTS.items()}, ridge=s.b.RIDGE,
                arms=stats.NAMES, arm_order=list(s.ARMS), margin='WebBased minus Recon',
                exposures={k: dict(flow_zero_based=list(f), gaps=t) for k, (f, t) in s.MODES.items()},
                gap_bounds='float32(j*log(2)), j=1..16 inclusive, equality goes up',
                projection='A length-specific product marginals of absolute deviations',
                donor='B/C separately, exact length, other group, one-to-one, no labels',
                patterns=list(s.KEYS), pattern_seen_bits=dict(A=1, B=2),
                primary='coarse.multi, structure-balanced W/R AUC and 8-class macro-F1',
                controls=list(stats.PRIMARY), contrasts=[list(p) for p in stats.PAIRS],
                rank_rtol=s.RANK_TOL, tie_atol=s.TIE,
                bootstrap=dict(seed=42, draws=stats.DRAWS, macro='receiver_group', auc='structure',
                               fixed_donors=True, quantiles=[.025, .975]),
                train_only=True, formal_training=False, automatic_training=False)


def previous(repo):
    view = snapshot(repo, 'origin', REF, prior.OUT, FILES+[RECEIPT])
    check(sha(view.data(RECEIPT)) == RECEIPT_SHA, 'L receipt hash drift')
    cfg, audit, summary, seal = (view.json(x) for x in ('config.json', 'audit.json', 'summary.json', RECEIPT))
    expected = prior.configuration(BASE)
    expected['dataset']['torch'] = cfg['dataset']['torch']
    check(cfg == expected and seal['source_commit'] == audit['source_commit'] == BASE
          and seal['protocol'] == audit['protocol'] == prior.LOCK and seal['passes'] == 2
          and seal['passed'] and seal['recomputed'] and audit['prior_reproduced'] and audit['passed']
          and seal['sha256'] == {f: sha(view.data(f)) for f in FILES}
          and audit['files'] == {f: sha(view.data(f)) for f in FILES if f != 'audit.json'}
          and audit['cohort_sha256'] == first.inp.COHORT and audit['train_graph_reads'] == 107621
          and audit['group_overlap'] == audit['ordered_forward_calls'] == audit['model_updates']
          == audit['validation_reads'] == audit['test_reads'] == audit['formal_predictions_changed'] == 0
          and not audit['automatic_training'] and summary['class_order'] == LABELS, 'L provenance drift')
    archive = view.rows('held_train.jsonl.gz')
    check(prior.stats.validate(archive) == summary['coverage']['C']
          and prior_launch.anchor(archive) == prior_launch.ANCHOR, 'L identity or prediction drift')
    prior_launch.verify_trace(summary)
    return audit, summary, archive


def load_cache(repo):
    audit, summary, archive = previous(repo)
    old, ref, estimates = history.previous(repo)
    rows, n, meta = first.read_train(repo)
    check(sha(meta.numpy().tobytes()) == audit['metadata_sha256'] == old['metadata_sha256']
          and audit['flow_sha256'] == old['flow_sha256'] and ref['coverage']['all']['incomplete'] == 0,
          'Historical training hash or completeness drift')
    return old, ref, estimates, summary, archive, rows, n, meta


def split_counts(y, n, folds):
    return {name: stats.coverage(y[mask], n[mask])
            for name, mask in [('train', folds >= 0), ('A', folds < 3), ('B', folds == 3), ('C', folds == 4)]}


def support(inputs, n, meta, complete, estimates, summary, archive):
    ids, groups, labels, folds, original, plan = inputs[:6]
    check(plan == summary['splits'] and {k: plan[k]['n'] for k in SIZES} == SIZES
          and complete.all(), 'A/B/C or chain drift')
    idx = prior.prior.prev.verify_cohort(inputs, n, complete, estimates, archive)
    counts = split_counts(np.asarray(labels), n.numpy(), folds.numpy())
    for part, block in counts.items():
        for name, metrics in block.items():
            check(metrics['windows'] == summary['coverage'][part][name]['windows_0_to_19'],
                  'Length support drift')
    check(all(tuple(counts[t]['all'][k if k == 'multi' else 'one'] for t in 'BC') == sizes
              for k, sizes in COUNTS.items()), 'Probe denominators')
    mapping = s.partners(ids, groups, n, folds)
    check(torch.equal(torch.where(n == 1, -1, mapping), original), 'Historical donor drift')
    scopes = s.strata(meta, n, folds, torch.as_tensor(labels)[folds == 3].tolist())
    records = [dict(sample_id=ids[i], group_id=groups[i], label=int(labels[i]), windows=int(n[i]),
                    donor=ids[int(mapping[i])] if n[i] else None, scope=z,
                    pred={} if n[i] else None, margin={} if n[i] else None)
               for i, z in zip(idx, scopes)]
    check(len(records) == len(idx) and stats.binding(records) == plan['C']['ids_sha'], 'C order')
    return mapping, records, counts


def scope_hash(records):
    scoped = [[r['sample_id'], r['scope'], r['donor']] for r in records]
    return sha(json.dumps(scoped, separators=(',', ':'), sort_keys=True).encode())


def verify_columns(trace, flow, n):
    check(len(trace) == len(n) and all(t.nodes == int(w)+1 and t.links == int(w) and t.ip_sums
          and len(t.direction) == t.nodes and set(t.direction) <= {'0', '1'}
          for t, w in zip(trace, n.tolist())), 'Unexpected original graph mask')
    raw = np.array([[t.direction.count('0'), t.ip_sums[0], t.direction.count('1'), t.ip_sums[1]]
                    for t in trace])
    check(np.array_equal(raw, flow[:, list(s.MINIMAL)].numpy()), 'Flow counts or IP bytes disagree')
    return len(trace)


def diagnose(flow, n, meta, folds, mapping, labels_b, records):
    check(flow.shape == (len(n), 82) and torch.isfinite(flow).all()
          and len(labels_b) == int((folds == 3).sum()), 'Bad Flow or B targets')
    held = torch.where(folds == 4)[0]
    tech = {}
    for scope, single in (('multi', False), ('single', True)):
        take = n == 1 if single else n >= 2
        selected = torch.where(take[held])[0]
        target = labels_b[take[folds == 3]]
        tech[scope] = {}
        for mode in s.MODES:
            index, scores, diagnostics = s.probe(flow, n, meta, folds, mapping, single, mode, target)
            check(torch.equal(held[selected], index), 'Probe receiver order')
            predictions = scores.argmax(2).tolist()
            margins = (scores[:, :, 1]-scores[:, :, 3]).tolist()
            for j, p, m in zip(selected.tolist(), predictions, margins):
                records[j]['pred'][mode] = p
                records[j]['margin'][mode] = m
            tech[scope][mode] = diagnostics
            print('Closed-form diagnostics', scope, mode, 'B', len(target), 'C', len(index), flush=True)
    return tech


def compute(repo, rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old, ref, estimates, summary_l, archive, rows, n, meta = load_cache(repo)
    graphs = prior.trace.Graphs(repo, rows)
    flow, complete, topology = first.original(graphs, n, meta)
    check(graphs.reads == len(rows) and sha(flow.numpy().tobytes()) == old['flow_sha256']
          and topology == ref['relation_in_degrees'], 'Original training scan drift')
    verified = verify_columns(graphs.trace, flow, n)
    inputs = history.identity(rows, n, meta, complete, old, ref)
    mapping, records, counts = support(inputs, n, meta, complete, estimates, summary_l, archive)
    del estimates, archive, graphs
    print('L provenance, receiver IDs, lengths, donors and four Flow columns checked.', flush=True)
    folds = inputs[3]
    tech = diagnose(flow, n, meta, folds, mapping, torch.tensor(inputs[2])[folds == 3], records)
    held = stats.summarize(records)
    check(held['coverage'] == counts['C'], 'C recount')
    summary = dict(splits=inputs[5], class_order=LABELS, coverage=counts, diagnostics=tech, held=held)
    files = {'config.json': dump(configuration(rev)), 'held_train.jsonl.gz': pack(records),
             'summary.json': dump(summary), 'report.md': stats.report(summary).encode('utf-8')}
    files['audit.json'] = dump(dict(source_commit=rev, protocol=LOCK, prior_receipt_sha256=RECEIPT_SHA,
        prior_verified=True, passed=True, prior_decisions_sha256=prior_launch.ANCHOR,
        first_receipt_sha256=history.RECEIPT_SHA, train_graph_reads=len(rows), verified_columns=verified,
        flow_sha256=old['flow_sha256'], metadata_sha256=old['metadata_sha256'],
        cohort_sha256=first.inp.COHORT, group_overlap=0, same_length_permutation=True,
        matched_multi=held['sizes']['multi'], matched_single=held['sizes']['single'],
        c_scope_sha256=scope_hash(records),
        expectation_ridge_fits=sum(len(t['by_length']) for block in tech.values() for t in block.values()),
        diagnostic_ridge_fits=sum(len(t['designs']) for block in tech.values() for t in block.values()),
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
