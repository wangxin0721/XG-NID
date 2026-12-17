"""Read back both commits, independently recount all C records and rebuild from raw train graphs."""
import gzip
import json

import flow_mean_preflight as run
import launch_flow_edge_deviation as driver
from dpti_replay import check, LABELS
from flow_mean_stats import summarize, report

# In stage three's original C order, bind each matched ID to its local.template decision.
ANCHOR = '3db157e095a98cd51100f9ad9103956509bc95bc371713a997cbf96c08dd41e9'
FIT = 13169
SIZES = [64658,21323,21640]


def anchor(records):
    return run.b.digest('|'.join(r['sample_id']+'='+str(r['pred']['given_mu']['J4'])
                                 for r in records if r['pred'] is not None))


def verify(view, files, rev):
    for k,v in files.items():
        check(view.data(k)==v, 'GitHub bytes differ '+k)
    config,audit,summary = (view.json(k+'.json') for k in ('config','audit','summary'))
    check(config==run.configuration(rev) and audit['passed'] and audit['prior_reproduced']
          and audit['source_commit']==rev and audit['protocol']==run.LOCK
          and audit['prior_receipt_sha256']==run.RECEIPT_SHA
          and audit['first_receipt_sha256']==run.history.RECEIPT_SHA
          and audit['cohort_sha256']==run.first.inp.COHORT
          and audit['train_graph_reads']==driver.TRAIN and audit['replayed_template_decisions']==driver.MATCHED
          and audit['classification_ridge_fits']==10 and audit['fixed_replays']==4
          and audit['expectation_ridge_fits']==3 and not audit['automatic_training']
          and audit['test_reads']==audit['validation_reads']==audit['model_updates']==audit['group_overlap']
          ==audit['formal_predictions_changed']==audit['ordered_forward_calls']==0
          and audit['files']=={k:run.sha(view.data(k)) for k in run.FILES if k!='audit.json'},
          'Run identity, file hash or scope drift')
    records = list(map(json.loads,gzip.decompress(view.data('held_train.jsonl.gz')).splitlines()))
    check(anchor(records)==ANCHOR,'Third stage prediction binding changed')
    held = summarize(records)
    splits,technical = summary['splits'],summary['structure']
    check(held==summary['held'] and summary['class_order']==LABELS
          and [splits[k]['n'] for k in 'ABC']==SIZES and sum(SIZES)==driver.TRAIN
          and splits['C']['n']==held['held_rows']==driver.HELD and held['split_ids']==splits['C']['ids_sha']
          and splits['C']['matched']==held['matched']==technical['prior_decisions']==driver.MATCHED
          and splits['B']['matched']==technical['fit_rows']==FIT and technical['signed_coordinates_identical']
          and max(technical['max_abs_error'].values())<=technical['tolerance']==run.edge.TOL
          and max(technical['prior_errors'].values())<=run.edge.TOL
          and report(summary).encode()==view.data('report.md'),'J0-J4 paired diagnostics or summary drift')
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
