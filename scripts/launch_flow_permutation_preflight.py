"""Require two-stage publication and recount the compressed training-C export."""
import gzip
import json

import flow_permutation_preflight as run
import launch_flow_edge_deviation as driver
from dpti_replay import check, LABELS

SIZES = [64658,21323,21640]
FIT = 13169
ANCHORS = {
    'no_mu': {'K0':'848d57641b61e8d0d5f37f6e2baf4cb583f6cc7ebe32f0699d50cff437822003',
              'K1':'c732cd1c89bce3be98cfd426df2a614a2ae525e2d884cd18f2688e30afade540'},
    'given_mu': {'K0':'3d585259e6ebe574b77235ef0f7f40a0f03046e41f639b730956b0af1e60fd87',
                 'K1':'ca9a6e831a84f36e348bac249fc3d241a0d0a62b6b78f897c8eb3cc215fbe1cc'}
}


def anchors(rows):
    return {mode:{a:run.k.b.digest('|'.join(r['sample_id']+'='+str(r['pred'][mode][a])
                                          for r in rows if r['pred'] is not None)) for a in ('K0','K1')}
            for mode in run.k.j.WIDTH}


def verify(view, files, rev):
    for name,data in files.items():
        check(view.data(name)==data, 'GitHub bytes differ '+name)
    config,audit,summary = (view.json(k+'.json') for k in ('config','audit','summary'))
    check(config==run.configuration(rev) and audit['passed'] and audit['prior_reproduced']
          and audit['source_commit']==rev and audit['protocol']==run.LOCK
          and audit['prior_receipt_sha256']==run.RECEIPT_SHA
          and audit['first_receipt_sha256']==run.prev.history.RECEIPT_SHA
          and audit['cohort_sha256']==run.prev.first.inp.COHORT
          and audit['train_graph_reads']==audit['packet_counts_checked']==driver.TRAIN
          and audit['replayed_J0_J1_per_table']==2*driver.MATCHED and audit['diagnostic_ridge_fits']==22
          and audit['compact_equivalence_fits']==2 and audit['fixed_replays']==6
          and audit['expectation_ridge_fits']==3 and not audit['automatic_training']
          and audit['model_updates']==audit['group_overlap']==audit['ordered_forward_calls']
          ==audit['validation_reads']==audit['test_reads']==audit['formal_predictions_changed']==0
          and audit['files']=={k:run.sha(view.data(k)) for k in run.FILES if k!='audit.json'},
          'Run identity, file hash or scope drift')
    records = [json.loads(r) for r in gzip.decompress(view.data('held_train.jsonl.gz')).splitlines()]
    check(anchors(records)==ANCHORS, 'Prior prediction binding changed')
    held = run.stats.summarize(records)
    run.check_recon(held['coverage'])
    plan,technical,cov = summary['splits'],summary['structure'],summary['coverage']
    check(held==summary['held'] and summary['class_order']==LABELS
          and [plan[q]['n'] for q in 'ABC']==SIZES and sum(SIZES)==driver.TRAIN
          and held['held_rows']==plan['C']['n']==driver.HELD and held['split_ids']==plan['C']['ids_sha']
          and plan['C']['matched']==held['matched']==technical['replayed_per_arm']==driver.MATCHED
          and technical['fit_rows']==plan['B']['matched']==FIT
          and cov['C']==held['coverage'] and audit['recon_C']==cov['C']['Recon']
          and technical['single_windows_checked']==cov['train']['all']['one']
          and max(technical['max_abs_error'].values())<=technical['tolerance']==run.k.edge.TOL
          and max(technical['prior_errors'].values())<=run.k.edge.TOL
          and run.stats.report(summary).encode('utf-8')==view.data('report.md'), 'C recount or report drift')
    for label,total in cov['train'].items():
        for metric in ('total','zero','one','incomplete','two','eligible','timing','any_active'):
            check(total[metric]==sum(cov[part][label][metric] for part in 'ABC'), 'Coverage sum drift')
    for mode in run.k.j.WIDTH:
        d = technical['diagnostics'][mode]
        check(d['compact_score_error']<=run.k.edge.TOL and set(d['local'])==set(run.k.ARMS),
              'Ridge identity or rank inventory')
    if run.RECEIPT in files:
        seal = view.json(run.RECEIPT)
        check(seal['passed'] and seal['recomputed'] and seal['source_commit']==rev
              and seal['protocol']==run.LOCK and seal['prior_results']==run.REF
              and seal['passes']==2 and seal['train_graphs_per_pass']==driver.TRAIN
              and seal['held_training_rows']==driver.HELD and seal['matched_diagnostic_rows']==driver.MATCHED
              and seal['model_updates']==seal['validation_reads']==seal['test_reads']
              ==seal['formal_predictions_changed']==0 and not seal['automatic_training']
              and seal['sha256']=={k:run.sha(view.data(k)) for k in run.FILES}, 'Unexpected receipt')


if __name__=='__main__':
    driver.main(run,verify)
