"""GitHub publication and independent receipt replay for T0–T6."""
import json

from dpti_replay import LABELS, check
import short_payload_preflight as run
import launch_flow_edge_deviation as driver

MATCHED = 18628


def verify(view, files, rev):
    check(all(view.data(k) == value for k,value in files.items()), 'GitHub readback differs')
    cfg, audit, summary = (view.json(k+'.json') for k in ('config','audit','summary'))
    cache = json.loads(run.CACHE.read_bytes())
    check(cfg == run.configuration(rev) and audit['passed'] and audit['prior_verified']
          and audit['files'] == {k:run.sha(view.data(k)) for k in run.FILES if k!='audit.json'}
          and audit['prior_receipt_sha256'] == run.RECEIPT_SHA and audit['source_commit'] == rev
          and audit['protocol'] == run.LOCK and audit['train_graph_reads'] == cache['train_rows'] == driver.TRAIN
          and audit['train_edges'] == cache['train_edges'] and audit['flow_sha256'] == cache['flow_sha256_expected']
          and audit['metadata_sha256'] == cache['metadata_sha256'] and audit['rotations'] == run.stats.DRAWS
          and audit['bootstrap'] == run.stats.BOOT and audit['new_readouts'] == 8
          and audit['ordered_forward_calls'] == audit['model_updates'] == audit['group_overlap']
          == audit['formal_predictions_changed'] == audit['validation_reads'] == audit['test_reads'] == 0
          and not audit['automatic_training'], 'T audit scope or hash drift')
    rows = run.unpack(view.data('held_train.jsonl.gz'))
    run.S.stats.validate(rows)
    check(len(rows) == len(set(v['sample_id'] for v in rows)) == driver.HELD
          and sum(v['out'] is not None for v in rows) == MATCHED
          and run.S.R.c_hash(rows) == audit['c_sha256'] == cache['c_sha256']
          and summary['coverage']['C'] == cache['C'] and summary['splits'] == cache['splits']
          and summary['class_order'] == LABELS and summary['packets']['outside_nonzero'] == 0
          and summary['packets']['packets'] == cache['train_rows']+cache['train_edges']
          and summary['replay']['changes'] == 0 and 0 <= summary['replay']['max_abs_error'] <= run.t.EPS
          and audit['prior_predictions_checked'] == summary['replay']['predictions']
          == 2*sum((7+int(v['exchange'] is not None)) for v in rows if v['windows']), 'S lineage changed')
    check(run.stats.summarize(rows) == summary['results']
          and run.stats.report(summary).encode() == view.data('report.md'), 'T C recount mismatch')
    if run.RECEIPT in files:
        seal = view.json(run.RECEIPT)
        check(seal['passed'] and seal['recomputed'] and seal['source_commit'] == rev
              and seal['protocol'] == run.LOCK and seal['prior_results'] == run.REF
              and seal['passes'] == 2 and seal['train_graphs_per_pass'] == driver.TRAIN
              and seal['held_training_rows'] == driver.HELD and seal['matched_diagnostic_rows'] == MATCHED
              and seal['model_updates'] == seal['formal_predictions_changed'] == seal['validation_reads']
              == seal['test_reads'] == 0 and not seal['automatic_training']
              and seal['sha256'] == {k:run.sha(view.data(k)) for k in run.FILES}, 'Receipt mismatch')


if __name__ == '__main__':
    driver.MATCHED = MATCHED
    driver.main(run,verify)
