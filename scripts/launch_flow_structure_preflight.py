"""Pinned, interruption-safe publication with independent fresh-process replay."""
import gzip
import json
from pathlib import Path

import numpy as np
import flow_structure_preflight as run
import launch_flow_edge_deviation as driver
from dpti_replay import LABELS, check

MATCHED = sum(v[1] for v in run.COUNTS.values())


def check_support(cache, held):
    check(held['coverage']['Recon'] == cache['recon_C'] and held['coverage']['all'] == cache['C']
          and held['overlap']['multi'] == cache['multi_overlaps'], 'Cached length or time support drift')
    for key, ref in cache['C_support'].items():
        entry = held['tables']['coarse'][key]
        auc = entry['auc']['structure']
        check(entry['n'] == ref['rows'] and auc['strata'] == ref['mixed_strata']
              and all(auc[k] == ref[k] for k in ('web', 'recon', 'pairs'))
              and auc['largest_share'] == (ref['largest']/ref['pairs'] if ref['pairs'] else None),
              'Mixed-structure support drift '+key)


def check_designs(summary, rows):
    for part, (fit, held) in run.COUNTS.items():
        single = part == 'single'
        for mode, (columns, timing) in run.s.MODES.items():
            table = summary['diagnostics'][part][mode]
            ranks, sizes = table['designs'], table['by_length']
            limit = 1 if single else 19
            packet = limit*(6 if timing == 'off' else 7)
            common = 20+len(columns)
            widths = [20+6*limit, 20+packet, common+packet]+[common+3*packet]*3
            check((table['B'], table['C']) == (fit, held) and sum(table['B_support']) == fit
                  and set(sizes) == ({'1'} if single else {str(i) for i in range(2, 20)})
                  and set(ranks) == set(run.s.ARMS[1:]), 'Incomplete probe table')
            for name, width in zip(run.s.ARMS[1:], widths):
                v = ranks[name]
                check(v['width'] == width and 0 <= v['rank'] <= width and 0 <= v['varying'] <= width,
                      'Wrong readout width or rank')
            for n, block in sizes.items():
                check(all(summary['coverage'][k]['all']['windows'][int(n)] == block[k] for k in 'ABC')
                      and all(np.isfinite(v) and v >= 0 for t in block['mse'].values() for v in t.values()),
                      'Length-specific reference support or errors')
            hist = table['B_label_hist']
            check(all(sum(hist[int(n)]) == v['B'] for n, v in sizes.items()), 'Bad length vote counts')
            if mode == 'coarse':
                for r in rows:
                    if str(r['windows']) in sizes:
                        h = hist[r['windows']]
                        check(r['pred'][mode][0] == h.index(max(h)) and
                              abs(r['margin'][mode][0]-(h[1]-h[3])/sum(h)) <= run.s.TIE,
                              'Length reference drift')


def verify(view, files, rev):
    for name, data in files.items():
        check(view.data(name) == data, 'GitHub bytes differ '+name)
    cache = json.loads((Path(__file__).resolve().parents[1]/'docs'/(run.OUT+'_cache.json')).read_bytes())
    cfg, audit, summary = (view.json(n+'.json') for n in ('config', 'audit', 'summary'))
    check(cfg == run.configuration(rev) and audit['passed'] and audit['prior_verified']
          and audit['source_commit'] == rev and audit['protocol'] == cache['protocol'] == run.LOCK
          and audit['prior_receipt_sha256'] == cache['prior_receipt_sha256'] == run.RECEIPT_SHA
          and audit['prior_decisions_sha256'] == run.prior_launch.ANCHOR
          and audit['first_receipt_sha256'] == run.history.RECEIPT_SHA
          and audit['cohort_sha256'] == run.first.inp.COHORT and audit['same_length_permutation']
          and audit['train_graph_reads'] == audit['verified_columns'] == driver.TRAIN
          and audit['flow_sha256'] == cache['flow_sha256_expected']
          and audit['metadata_sha256'] == cache['metadata_sha256']
          and audit['expectation_ridge_fits'] == 95 and audit['diagnostic_ridge_fits'] == 60
          and not audit['automatic_training'] and audit['ordered_forward_calls'] == audit['model_updates']
          == audit['group_overlap'] == audit['formal_predictions_changed'] == audit['validation_reads']
          == audit['test_reads'] == 0 and audit['files'] == {k: run.sha(view.data(k)) for k in run.FILES
                                                              if k != 'audit.json'}, 'Scope or hash drift')
    rows = [json.loads(r) for r in gzip.decompress(view.data('held_train.jsonl.gz')).splitlines()]
    check(run.scope_hash(rows) == audit['c_scope_sha256'] == cache['c_scope_sha256'],
          'Held C structural assignment or donor drift')
    held = run.stats.summarize(rows)
    check(held == summary['held'] and held['held_rows'] == driver.HELD
          and held['matched'] == MATCHED
          and held['sizes']['multi'] == audit['matched_multi'] == run.COUNTS['multi'][1]
          and held['sizes']['single'] == audit['matched_single'] == run.COUNTS['single'][1]
          and summary['class_order'] == LABELS and summary['splits'] == cache['splits']
          and summary['coverage']['C'] == held['coverage']
          and held['split_ids'] == cache['splits']['C']['ids_sha']
          and run.stats.report(summary).encode('utf-8') == view.data('report.md'), 'C recount mismatch')
    check_support(cache, held)
    check_designs(summary, rows)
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
    # This isolated launcher counts the primary and separately fitted single-window rows.
    driver.MATCHED = MATCHED
    driver.main(run, verify)
