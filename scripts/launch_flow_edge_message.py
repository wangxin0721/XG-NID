"""Validate only the pinned message experiment, reusing the audited two-pass driver."""
import gzip
import json

import flow_edge_message as run
from flow_edge_message_stats import summarize, report
import launch_flow_edge_deviation as driver


def verify(view, files, rev):
    check = run.check
    for k, value in files.items():
        check(view.data(k) == value, 'GitHub bytes differ ' + k)
    cfg, audit, summary = (view.json(k+'.json') for k in ('config', 'audit', 'summary'))
    check(cfg == run.configuration(rev) and audit['source_commit'] == rev and
          audit['protocol'] == run.LOCK and audit['prior_receipt_sha256'] == run.RECEIPT_SHA and
          audit['passed'] and audit['prior_reproduced'] and audit['train_graph_reads'] == driver.TRAIN and
          audit['formal_predictions_changed'] == audit['model_updates'] == audit['group_overlap'] == 0 and
          audit['validation_reads'] == audit['test_reads'] == audit['ordered_forward_calls'] == 0 and
          audit['probe_fits'] == len(run.msg.ARMS) and audit['fixed_replays'] == len(run.msg.REPLAY)
          and audit['packet_path_checked'] and not audit['automatic_training'] and
          audit['files'] == {k:run.sha(view.data(k)) for k in run.FILES if k != 'audit.json'},
          'Experiment lineage or audit')
    records = list(map(json.loads, gzip.decompress(view.data('held_train.jsonl.gz')).splitlines()))
    held = summarize(records)
    splits, technical, path = summary['splits'], summary['structure'], summary['packet_path']
    wanted = run.sample_ids(records)
    selected = set(wanted)
    check(path['passed'] and path['graphs'] == len(wanted) and path['sample_ids'] == wanted and
          path['lengths'] == [r['windows'] for r in records if r['sample_id'] in selected] and
          path['effective_edges'] == sum(n for n in path['lengths'] if n >= 2) and
          path['projection_parameters'] == 2304 and path['open_max_abs'] > 0 and path['grad_norm'] > 0
          and path['frozen_bn_unchanged'] and path['zero_max_abs'] == path['short_max_abs']
          == path['optimizer_steps'] == 0, 'Packet pathway audit')
    check(held == summary['held'] and held['held_rows'] == splits['C']['n'] == driver.HELD
          and held['split_ids'] == splits['C']['ids_sha'] and
          held['matched'] == splits['C']['matched'] == driver.MATCHED and
          sum(s['n'] for s in splits.values()) == driver.TRAIN and technical['prior_probes'] == 8
          and technical['position_fits'] == len(technical['prior_fits']) == audit['position_ridge_fits']
          and max(technical['prior_errors'].values()) <= run.edge.TOL
          and max(technical['max_abs_error'].values()) <= technical['tolerance'] == run.edge.TOL
          and report(summary).encode() == view.data('report.md'), 'Recomputed diagnostic mismatch')
    if run.RECEIPT in files:
        receipt = view.json(run.RECEIPT)
        check(receipt['passed'] and receipt['recomputed'] and receipt['source_commit'] == rev
              and receipt['protocol'] == run.LOCK and receipt['prior_results'] == run.REF
              and receipt['passes'] == 2 and receipt['held_training_rows'] == driver.HELD
              and receipt['matched_diagnostic_rows'] == driver.MATCHED
              and receipt['train_graphs_per_pass'] == driver.TRAIN
              and receipt['model_updates'] == receipt['validation_reads'] == receipt['test_reads']
              == receipt['formal_predictions_changed'] == 0 and not receipt['automatic_training']
              and receipt['sha256'] == {k:run.sha(view.data(k)) for k in run.FILES},
              'Unexpected publication receipt')


if __name__ == '__main__':
    driver.main(run,verify)
