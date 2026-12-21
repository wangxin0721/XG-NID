"""P0-P6 publication. Recount downloaded rows and require a second fresh graph pass."""
import gzip
import io
import json

from check_flow_context_source_cache import support_counts
from dpti_replay import LABELS, check
import flow_context_source_preflight as run
import launch_flow_edge_deviation as driver

MATCHED = sum(v[1] for v in run.prior.COUNTS.values())


def verify_tables(summary, cache):
    for part, sizes in run.prior.COUNTS.items():
        designs, replay = summary['designs'][part], summary['replay'][part]
        check(set(replay) == set(run.ANCHORS) and len(designs) == 14, 'Incomplete historical replay')
        for name, ref in run.ANCHORS.items():
            a = replay[name]
            check(a['reference'] == ref and a['predictions'] == sizes[1]*4 and a['rows'] == sizes[1]
                  and a['changed'] == 0 and 0 <= a['max_abs_error'] <= a['atol'] == run.p.TOL,
                  'Failed N replay')
        for mode in run.p.TIMES:
            width = (1 if part == 'single' else 19)*(7 if mode == 'exact' else 6)
            for g, cols in run.p.COLS.items():
                rec = designs[mode+'/'+g]
                check((rec['B'], rec['C']) == sizes and set(rec['designs']) == set(run.p.ARMS[:6]),
                      'B/C or arm support')
                expected = [len(run.p.BLOCK[g]), len(cols), len(cols)+width]+[len(cols)+3*width]*3
                for arm, d in zip(run.p.ARMS, expected):
                    z = rec['designs'][arm]
                    check(z['width'] == 20+d and 0 <= z['rank'] <= min(20+d, sizes[0])
                          and 0 <= z['varying'] <= z['width'], 'Source width or design rank')
    for scope, count in cache['C_support'].items():
        stat = summary['held']['slices'][scope]
        check(stat['same_donor'] == count['same_donor'] and stat['uncovered'] == count['missing']
              and stat['matched'] == count['matched']['rows'] and stat['n'] == count['full']['rows'],
              'Matched population drift')
        for mode in run.p.TIMES:
            for key, ref in [('full', count['full']), ('common', count['matched'])]:
                for t in stat[mode][key].values():
                    if not ref['rows']:
                        check(t is None, 'Empty stratum')
                    else:
                        check(t['n'] == ref['rows'] and t['auc']['pairs'] == ref['pairs']
                              and t['auc']['strata'] == ref['mixed_strata'], 'Conditional support drift')


def verify(view, files, rev):
    for k, data in files.items():
        check(view.data(k) == data, 'GitHub bytes differ '+k)
    cache = json.loads((run.DOCS/(run.OUT+'_cache.json')).read_bytes())
    cfg, audit, summary = (view.json(k+'.json') for k in ('config', 'audit', 'summary'))
    check(cfg == run.configuration(rev) and audit['passed'] and audit['prior_verified']
          and audit['source_commit'] == rev and audit['protocol'] == cache['protocol'] == run.LOCK
          and audit['prior_receipt_sha256'] == cache['prior_receipt_sha256'] == run.RECEIPT_SHA
          and cache['prior_results'] == run.REF and audit['cohort_sha256'] == run.prior.first.inp.COHORT
          and audit['train_graph_reads'] == audit['verified_columns'] == cache['train_rows'] == driver.TRAIN
          and summary['field_checks']['rows'] == driver.TRAIN and summary['rolling_review'] == run.ROLLING
          and audit['flow_sha256'] == cache['flow_sha256_expected']
          and audit['metadata_sha256'] == cache['metadata_sha256']
          and audit['column_sha256'] == cache['columns'] == run.COLUMN_SHA
          and audit['same_length_permutation'] and audit['matched_shape'] == cache['matched_shape']
          and audit['prior_predictions_checked'] == MATCHED*12 and audit['expectation_ridge_fits'] == 266
          and audit['diagnostic_ridge_fits'] == 168 and audit['n5_coefficient_rechecks'] == 28
          and not audit['automatic_training'] and audit['ordered_forward_calls'] == audit['model_updates']
          == audit['group_overlap'] == audit['formal_predictions_changed'] == audit['validation_reads']
          == audit['test_reads'] == 0 and audit['files'] == {k: run.sha(view.data(k)) for k in run.FILES
                                                              if k != 'audit.json'}, 'Scope or hash drift')
    with gzip.GzipFile(fileobj=io.BytesIO(view.data('held_train.jsonl.gz'))) as f:
        rows = [json.loads(line) for line in f]
    check(run.prior.scope_hash(rows) == audit['c_scope_sha256'] == cache['c_scope_sha256']
          and run.donor_hash(rows) == audit['shape_donor_sha256'] == cache['shape_donor_sha256']
          and support_counts(rows) == cache['C_support'], 'Structure or donor binding drift')
    held = run.stats.summarize(rows, summary['collisions'])
    check(held == summary['held'] and held['n'] == driver.HELD and held['ids'] == cache['splits']['C']['ids_sha']
          and held['coverage'] == summary['coverage']['C'] and held['coverage']['all'] == cache['C']
          and held['coverage']['Recon'] == cache['recon_C'] and summary['splits'] == cache['splits']
          and summary['class_order'] == LABELS and run.stats.report(summary).encode() == view.data('report.md'),
          'C recount mismatch')
    verify_tables(summary, cache)
    if run.RECEIPT in files:
        seal = view.json(run.RECEIPT)
        check(seal['passed'] and seal['recomputed'] and seal['source_commit'] == rev
              and seal['protocol'] == run.LOCK and seal['prior_results'] == run.REF
              and seal['passes'] == 2 and seal['train_graphs_per_pass'] == driver.TRAIN
              and seal['held_training_rows'] == driver.HELD and seal['matched_diagnostic_rows'] == MATCHED
              and seal['model_updates'] == seal['formal_predictions_changed'] == seal['validation_reads']
              == seal['test_reads'] == 0 and not seal['automatic_training']
              and seal['sha256'] == {k: run.sha(view.data(k)) for k in run.FILES}, 'Receipt mismatch')


if __name__ == '__main__':
    driver.MATCHED = MATCHED
    driver.main(run, verify)
