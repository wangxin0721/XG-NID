"""Use the existing two-pass, interruption-safe train-only publication driver."""
import gzip
import json

import flow_first_edge_preflight as run
import launch_flow_edge_deviation as driver
from dpti_replay import check, LABELS

SIZES = [64658,21323,21640]
FIT = 13169
NINE = 414
ANCHOR = '39cc3bcdccafc93f05a129771aa878f5050e6fe84962cdc61747ed5702a9152e'


def anchor(rows):
    data = '|'.join(r['sample_id']+'='+str(r['pred'][m][a])
                    for m in ('no_mu','given_mu') for a in ('L0','L1','L6')
                    for r in rows if r['pred'] is not None)
    return run.sha(data.encode())


def verify_trace(summary):
    for split,cov in summary['coverage'].items():
        table = summary['trace'][split]
        for label in ('all','Recon'):
            t = table[label]
            hist = cov[label]['windows_0_to_19']
            check(t['windows_0_to_19']==hist and t['nodes_ten']==t['forward_nine']==t['valid_nine']==hist[9]
                  and sum(hist)==t['total']==sum(t[k] for k in ('candidate_less','candidate_equal',
                                                               'candidate_more','count_unusable'))
                  and t['candidate_ten']==t['candidate_count_hist_0_20_plus'][10]
                  and t['ten_to_nine']<=min(t['candidate_ten'],hist[9]), 'Trace counters changed')
        recon = cov['Recon']
        check(table['zero']['total']==recon['zero'] and table['one']['total']==recon['one']
              and table['nine']['total']+table['other_multi']['total']==recon['eligible']
              and table['non_recon_nine']['total']+table['nine']['total']==table['all']['valid_nine'],
              'Short / nine / remaining counts changed')
    for label,total in summary['coverage']['train'].items():
        for metric in ('total','zero','one','incomplete','eligible','timing','any_active'):
            check(total[metric]==sum(summary['coverage'][t][label][metric] for t in 'ABC'), 'Split sum')
    check(summary['trace']['C']['nine']['total']==NINE,'C nine-window Recon drift')


def verify(view,files,rev):
    for name,data in files.items():
        check(view.data(name)==data,'GitHub bytes differ '+name)
    cfg,audit,summary = (view.json(n+'.json') for n in ('config','audit','summary'))
    check(cfg==run.configuration(rev) and audit['passed'] and audit['prior_reproduced']
          and audit['source_commit']==rev and audit['protocol']==run.LOCK
          and audit['prior_receipt_sha256']==run.RECEIPT_SHA
          and audit['first_receipt_sha256']==run.history.RECEIPT_SHA
          and audit['cohort_sha256']==run.first.inp.COHORT
          and audit['train_graph_reads']==audit['packet_counts_checked']==driver.TRAIN
          and audit['replayed_K_decisions']==6*driver.MATCHED and audit['diagnostic_ridge_fits']==18
          and audit['expectation_ridge_fits']==audit['fixed_L2_replays']==3
          and not audit['automatic_training'] and audit['ordered_forward_calls']==audit['model_updates']
          ==audit['group_overlap']==audit['formal_predictions_changed']==audit['validation_reads']
          ==audit['test_reads']==0 and audit['files']=={k:run.sha(view.data(k)) for k in run.FILES
                                                         if k!='audit.json'},'Scope or hash drift')
    rows = [json.loads(r) for r in gzip.decompress(view.data('held_train.jsonl.gz')).splitlines()]
    check(anchor(rows)==ANCHOR,'Historical K prediction binding')
    recounted = run.stats.summarize(rows)
    run.prior.check_recon(recounted['coverage'])
    plan,tech = summary['splits'],summary['structure']
    check(summary['class_order']==LABELS and recounted==summary['held']
          and [plan[q]['n'] for q in 'ABC']==SIZES and sum(SIZES)==driver.TRAIN
          and plan['C']['n']==recounted['held_rows']==driver.HELD and plan['C']['ids_sha']==recounted['split_ids']
          and plan['C']['matched']==recounted['matched']==tech['replayed_per_arm']==driver.MATCHED
          and plan['B']['matched']==tech['fit_rows']==FIT and summary['coverage']['C']==recounted['coverage']
          and audit['recon_C']==recounted['coverage']['Recon']
          and tech['checked']==summary['coverage']['train']['all']['eligible']
          and tech['tolerance']==run.k.edge.TOL
          and all(max(x.values())<=run.k.edge.TOL for x in
                  (tech['max_abs_error'],tech['previous']['max_abs_error'],tech['prior_errors']))
          and all(r['length_vote']==tech['length_votes'][str(r['windows'])] for r in rows if r['pred'])
          and run.stats.report(summary).encode('utf-8')==view.data('report.md'),'C recount mismatch')
    verify_trace(summary)
    for m in run.l.MODES:
        d = tech['diagnostics'][m]
        check(0<=d['L2_score_error']<=run.k.edge.TOL and set(d['local'])==set(run.l.FITTED),
              'L2 identity or rank inventory')
    if run.RECEIPT in files:
        seal = view.json(run.RECEIPT)
        check(seal['passed'] and seal['recomputed'] and seal['source_commit']==rev
              and seal['protocol']==run.LOCK and seal['prior_results']==run.REF
              and seal['passes']==2 and seal['train_graphs_per_pass']==driver.TRAIN
              and seal['held_training_rows']==driver.HELD and seal['matched_diagnostic_rows']==driver.MATCHED
              and seal['model_updates']==seal['formal_predictions_changed']==seal['validation_reads']
              ==seal['test_reads']==0 and not seal['automatic_training']
              and seal['sha256']=={k:run.sha(view.data(k)) for k in run.FILES},'Receipt mismatch')


if __name__=='__main__':
    driver.main(run,verify)
