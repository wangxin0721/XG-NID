"""Isolated V preflight. Only a complete readback and two matching passes seal it."""
import json

from dpti_replay import check
import within_structure_utility as run
import launch_flow_edge_deviation as driver


def verify(view, files, rev):
    check(all(view.data(k)==value for k,value in files.items()), 'V result readback drift')
    cfg,a,s = (view.json(k+'.json') for k in ('config','audit','summary'))
    cache = json.loads(run.CACHE.read_bytes())
    check(cfg==run.configuration(rev) and cfg['train_only'] and not cfg['formal_training']
          and a['source_commit']==rev and a['protocol']==run.LOCK and a['prior_verified']
          and a['passed'] and a['prior_receipt_sha256']==run.RECEIPT_SHA
          and a['files']=={k:run.sha(view.data(k)) for k in run.FILES if k!='audit.json'}
          and a['train_graph_reads']==driver.TRAIN==cache['train_rows']
          and a['prior_rows']==driver.HELD and a['train_edges']==cache['train_edges']
          and a['flow_sha256']==cache['flow_sha256_expected'] and a['metadata_sha256']==cache['metadata_sha256']
          and a['c_sha256']==cache['c_sha256'] and not a['automatic_training']
          and a['group_overlap']==a['structure_overlap']==a['ordered_forward_calls']
          ==a['formal_predictions_changed']==a['validation_reads']==a['test_reads']==a['model_updates']==0
          and a['bootstrap']==run.stats.BOOT and a['inner_group_folds']==5
          and (a['matched'],a['effective'])==run.EXPECTED[:2], 'V provenance or scope drift')
    rows = run.U.T.unpack(view.data('held_train.jsonl.gz'))
    run.binding(s,rows)
    check(run.stats.summarize(rows)==s['results'] and run.stats.report(s).encode()==view.data('report.md'),
          'V independent score recount failed')
    if run.RECEIPT in files:
        seal = view.json(run.RECEIPT)
        check(seal['passed'] and seal['recomputed'] and seal['source_commit']==rev
              and seal['protocol']==run.LOCK and seal['prior_results']==run.REF
              and seal['passes']==2 and seal['train_graphs_per_pass']==driver.TRAIN
              and seal['held_training_rows']==driver.HELD and seal['matched_diagnostic_rows']==a['matched']
              and seal['model_updates']==seal['formal_predictions_changed']==seal['validation_reads']
              ==seal['test_reads']==0 and not seal['automatic_training']
              and seal['sha256']=={k:run.sha(view.data(k)) for k in run.FILES}, 'V receipt drift')


if __name__=='__main__':
    # Receipt matched count includes identical-content donors. Effective N is separate.
    driver.MATCHED = run.EXPECTED[0]
    driver.main(run,verify)
