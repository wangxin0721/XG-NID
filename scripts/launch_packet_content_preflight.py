"""S0-S6 publication with failure recovery and two independent training-graph passes."""
import gzip
import io
import json

from dpti_replay import LABELS, check
import packet_content_preflight as run
from packet_content_preflight import p
import launch_flow_edge_deviation as driver

MATCHED = sum(v[1] for v in run.R.N.COUNTS.values())


def verify_tables(summary, audit):
    counts = summary['packets']
    check(counts['outside_nonzero'] == 0 and counts['empty']+counts['valid'] == counts['packets']
          and 0 <= counts['truncated'] <= counts['valid']
          and 0 <= counts['positive_all_zero'] <= counts['valid'], 'Masked packet counts')
    fits = 0
    for part, sizes in run.R.N.COUNTS.items():
        replay, designs = summary['replay'][part], summary['designs'][part]
        check(set(replay) == set(run.R.ANCHORS) and set(designs) == set(p.COLUMNS), 'Incomplete R replay')
        for a in replay.values():
            check(a['predictions'] == sizes[1]*4 and a['n'] == sizes[1] and a['changed'] == 0
                  and 0 <= a['max_abs_error'] <= p.TOL, 'R replay drift')
        for mode, d in designs.items():
            check((d['B'], d['C']) == sizes and set(d['designs']) == set(p.TRAINED)
                  and d['fixed_weight_checked'] == ['S2', 'S5']
                  and d['no_content_checked'] == summary['held']['slices'][part]['no_payload']
                  and set(d['estimates']) == set(map(str, run.SPLITS[part])), 'Design support drift')
            for name, width in zip(p.TRAINED, (0, 102, 134, 198, 198, 198)):
                entry = d['designs'][name]
                check(entry['width'] == 20+len(p.COLUMNS[mode])+width
                      and 0 <= entry['rank'] <= min(entry['width'], sizes[0])
                      and 0 <= entry['varying'] <= entry['width'], 'Wrong arm width or rank')
            for k, items in d['estimates'].items():
                check(len(items) == 2, 'Missing direction')
                for row in items:
                    check(all(0 <= row[t] <= summary['coverage'][t]['all']['windows'][int(k)] for t in 'ABC')
                          and row['active'] == (row['A'] >= 2)
                          and (row['mse'] is not None) == (row['active'] and row['C'] > 0),
                          'Expectation coverage')
                    fits += int(row['active'])
    check(audit['expectation_ridge_fits'] == fits, 'Unexpected number of reference fits')


def verify(view, files, rev):
    for k, data in files.items():
        check(view.data(k) == data, 'GitHub bytes differ '+k)
    cache = json.loads((run.DOCS/(run.OUT+'_cache.json')).read_bytes())
    cfg, audit, summary = (view.json(k+'.json') for k in ('config', 'audit', 'summary'))
    check(cfg == run.configuration(rev) and audit['passed'] and audit['prior_verified']
          and audit['source_commit'] == rev and audit['protocol'] == cache['protocol'] == run.LOCK
          and audit['prior_receipt_sha256'] == cache['prior_receipt_sha256'] == run.RECEIPT_SHA
          and cache['prior_results'] == run.REF and cache['prior_source'] == run.BASE
          and audit['cohort_sha256'] == run.R.N.first.inp.COHORT
          and audit['train_graph_reads'] == audit['verified_columns'] == cache['train_rows'] == driver.TRAIN
          and summary['packets']['packets'] == cache['train_edges']+driver.TRAIN
          and audit['flow_sha256'] == cache['flow_sha256_expected']
          and audit['metadata_sha256'] == cache['metadata_sha256']
          and audit['prior_predictions_checked'] == MATCHED*8
          and audit['diagnostic_ridge_fits'] == 24 and not audit['automatic_training']
          and audit['ordered_forward_calls'] == audit['model_updates'] == audit['group_overlap']
          == audit['formal_predictions_changed'] == audit['validation_reads'] == audit['test_reads'] == 0
          and audit['files'] == {k: run.sha(view.data(k)) for k in run.FILES
                                  if k != 'audit.json'}, 'Scope or hash drift')
    with gzip.GzipFile(fileobj=io.BytesIO(view.data('held_train.jsonl.gz'))) as f:
        rows = [json.loads(line) for line in f]
    check(run.R.c_hash(rows) == audit['c_sha256'] == cache['c_sha256'], 'C identity drift')
    held = run.stats.summarize(rows)
    check(held == summary['held'] and held['n'] == driver.HELD and held['ids'] == cache['splits']['C']['ids_sha']
          and held['coverage'] == summary['coverage']['C'] == cache['C']
          and sum(i*n for i, n in enumerate(summary['coverage']['train']['all']['windows'])) == cache['train_edges']
          and summary['splits'] == cache['splits'] and summary['class_order'] == LABELS
          and run.stats.report(summary).encode() == view.data('report.md'), 'C recount mismatch')
    verify_tables(summary, audit)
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
