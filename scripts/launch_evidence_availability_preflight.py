"""Publish only the U train-internal diagnostics with a second clean-process replay."""
import json

from dpti_replay import LABELS, check
import evidence_availability_preflight as run
import launch_flow_edge_deviation as driver


def verify(view, files, rev):
    check(all(view.data(k)==value for k,value in files.items()), 'U result readback drift')
    cfg,a,s = (view.json(k+'.json') for k in ('config','audit','summary'))
    cache = json.loads(run.CACHE.read_bytes())
    check(cfg==run.configuration(rev) and a['source_commit']==rev and a['protocol']==run.LOCK
          and a['passed'] and a['prior_verified'] and a['prior_receipt_sha256']==run.RECEIPT_SHA
          and a['files']=={k:run.sha(view.data(k)) for k in run.FILES if k!='audit.json'}
          and a['train_graph_reads']==driver.TRAIN==cache['train_rows']
          and a['train_edges']==cache['train_edges'] and a['flow_sha256']==cache['flow_sha256_expected']
          and a['metadata_sha256']==cache['metadata_sha256'] and not a['automatic_training']
          and a['group_overlap']==a['ordered_forward_calls']==a['formal_predictions_changed']
          ==a['validation_reads']==a['test_reads']==a['model_updates']==0
          and a['paired_rotations']==run.T.stats.DRAWS and a['bootstrap']==run.stats.BOOT
          and a['refit_controls']==run.u.REPEATS and a['inner_group_folds']==run.u.FOLDS,
          'U provenance or scope drift')
    rows = run.T.unpack(view.data('held_train.jsonl.gz'))
    history = s['replay']
    check(len(rows)==driver.HELD and run.T.S.R.c_hash(rows)==a['c_sha256']==cache['c_sha256']
          and run.T.S.stats.binding(rows)==cache['splits']['C']['ids_sha']
          and s['splits']==cache['splits'] and s['class_order']==LABELS
          and history['S']['changes']==0 and history['S']['predictions']==run.PRIOR
          and 0<=history['S']['max_abs_error']<=run.T.t.EPS
          and 0<=history['T']['max_abs_error']<=run.T.t.EPS
          and history['T']['decisions']==a['historical_decisions']>=6*sum(r['windows']>0 for r in rows)
          and history['T']['single']==run.EXPECTED, 'U replay or ID mismatch')
    design = s['design']
    folds = design['oof']['folds']
    count = s['splits']['B']['n']
    check(len(folds)==run.u.FOLDS and sum(r['held'] for r in folds)==count
          and all(r['fold']==k and r['overlap']==0 and r['held']>0 and r['fit']+r['held']==count
                  for k,r in enumerate(folds))
          and all(sum(sum(row) for part in design['coverage'][j] for row in part)==s['splits'][j]['n']
                  for j in 'ABC')
          and len(design['specs'])==a['classification_probes']==len(run.u.ARMS)-1
          and all(r['fit']==count for r in design['specs'].values()), 'U fold or support drift')
    check(run.stats.summarize(rows,design)==s['results']
          and run.stats.report(s).encode()==view.data('report.md'), 'U recomputation drift')
    if run.RECEIPT in files:
        seal = view.json(run.RECEIPT)
        check(seal['passed'] and seal['recomputed'] and seal['source_commit']==rev
              and seal['protocol']==run.LOCK and seal['prior_results']==run.REF
              and seal['passes']==2 and seal['train_graphs_per_pass']==driver.TRAIN
              and seal['held_training_rows']==seal['matched_diagnostic_rows']==driver.HELD
              and seal['model_updates']==seal['formal_predictions_changed']==seal['validation_reads']
              ==seal['test_reads']==0 and not seal['automatic_training']
              and seal['sha256']=={k:run.sha(view.data(k)) for k in run.FILES}, 'U receipt drift')


if __name__=='__main__':
    # U has diagnostic readouts on every C row, including one-packet graphs.
    # Exact donor coverage is reported separately for each U4 and U5 control.
    driver.MATCHED = driver.HELD
    driver.main(run,verify)
