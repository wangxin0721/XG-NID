"""R0-R6 publication. Verify both raw passes and the independent exported-row recount."""
import gzip
import io
import json

from dpti_replay import LABELS, check
import flow_rolling_source_preflight as run
from flow_rolling_source_preflight import r
import launch_flow_edge_deviation as driver

MATCHED = sum(v[1] for v in run.N.COUNTS.values())


def verify_tables(summary, cache):
    coverage = summary['coverage']
    for part, sizes in run.N.COUNTS.items():
        replay, designs = summary['replay'][part], summary['designs'][part]
        check(set(replay) == set(run.ANCHORS) and set(designs) == set(r.GROUPS), 'Incomplete P replay')
        for a in replay.values():
            check(a['predictions'] == sizes[1]*4 and a['n'] == sizes[1] and a['changed'] == 0
                  and 0 <= a['max_abs_error'] <= r.TOL, 'P replay drift')
        span = 1 if part == 'single' else 19
        counts = {str(k): [coverage[s]['all']['windows'][k] for s in 'ABC']
                  for k in ([1] if span == 1 else range(2, 20))}
        for g, design in designs.items():
            check((design['B'], design['C']) == sizes and design['ABC'] == counts
                  and set(design['designs']) == set(r.ARMS), 'Design support drift')
            width = len(r.COLUMNS[g])
            widths = (len(r.BLOCK[g]), width, width+7*span, width+6*span)
            for arm, d in zip(r.ARMS, widths):
                z = design['designs'][arm]
                check(z['width'] == 20+d and 0 <= z['rank'] <= min(20+d, sizes[0])
                      and 0 <= z['varying'] <= z['width'], 'Wrong width or rank')
    for key, expected in cache['constraints'].items():
        subset = summary['held']['slices'][key]
        check(subset['n'] == expected['n'], 'Lost C samples')
        for mode, item in expected['matches'].items():
            check(all(subset['match'][mode][k] == v for k, v in item.items()), 'Pair support drift')
    provenance = summary['provenance']
    check(provenance['checked_reference_blobs'] == run.REVIEW
          and sum(provenance['file_counts']) == driver.TRAIN
          and not any(provenance[k] for k in ('capture_control_verified', 'historical_members_verified',
                  'availability_verified', 'absence_of_leakage_verified')), 'Unverified provenance claim')
    rolling = summary['rolling']
    checks = list(rolling['current_term'].values())
    check(len(checks) == 18 and all(v['below']+v['equal']+v['above'] == driver.TRAIN for v in checks)
          and sum(v['below'] for v in checks) == rolling['violations']
          and all(v['rows'] == driver.TRAIN for v in rolling['fields'].values()), 'Rolling source checks')


def verify(view, files, rev):
    for k, data in files.items():
        check(view.data(k) == data, 'GitHub bytes differ '+k)
    cache = json.loads((run.DOCS/(run.OUT+'_cache.json')).read_bytes())
    cfg, audit, summary = (view.json(k+'.json') for k in ('config', 'audit', 'summary'))
    check(cfg == run.configuration(rev) and audit['passed'] and audit['prior_verified']
          and audit['source_commit'] == rev and audit['protocol'] == cache['protocol'] == run.LOCK
          and audit['prior_receipt_sha256'] == cache['prior_receipt_sha256'] == run.RECEIPT_SHA
          and cache['prior_results'] == run.REF and cache['prior_source'] == run.BASE
          and audit['cohort_sha256'] == run.N.first.inp.COHORT
          and audit['train_graph_reads'] == audit['verified_columns'] == cache['train_rows'] == driver.TRAIN
          and summary['original_fields']['rows'] == driver.TRAIN
          and audit['flow_sha256'] == cache['flow_sha256_expected']
          and audit['metadata_sha256'] == cache['metadata_sha256']
          and audit['prior_predictions_checked'] == MATCHED*8 and audit['expectation_ridge_fits'] == 304
          and audit['diagnostic_ridge_fits'] == 64 and not audit['automatic_training']
          and audit['ordered_forward_calls'] == audit['model_updates'] == audit['group_overlap']
          == audit['formal_predictions_changed'] == audit['validation_reads'] == audit['test_reads'] == 0
          and audit['files'] == {k: run.sha(view.data(k)) for k in run.FILES
                                  if k != 'audit.json'}, 'Scope or hash drift')
    with gzip.GzipFile(fileobj=io.BytesIO(view.data('held_train.jsonl.gz'))) as f:
        rows = [json.loads(line) for line in f]
    check(run.c_hash(rows) == audit['c_sha256'] == cache['c_sha256']
          and run.stats.scope_counts(rows, False) == cache['constraints'], 'C support drift')
    held = run.stats.summarize(rows)
    check(held == summary['held'] and held['n'] == driver.HELD and held['ids'] == cache['splits']['C']['ids_sha']
          and held['coverage'] == summary['coverage']['C'] == cache['C']
          and sum(i*n for i, n in enumerate(summary['coverage']['train']['all']['windows'])) == cache['train_edges']
          and summary['splits'] == cache['splits'] and summary['class_order'] == LABELS
          and run.stats.report(summary).encode() == view.data('report.md'), 'C recount mismatch')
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
