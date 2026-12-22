"""Publish only X, verify byte binding, recount, and require independent pass 2."""
import json
from dpti_replay import check
import launch_flow_edge_deviation as driver
import residual_evidence_preflight as run


def verify(view, files, rev):
    check(all(view.data(k)==v for k,v in files.items()),'X published bytes changed')
    cfg,a,s = (view.json(k+'.json') for k in ('config','audit','summary'))
    cache = json.loads(run.CACHE.read_bytes())
    check(cfg==run.configuration(rev) and cfg['train_only'] and not cfg['formal_training']
          and a['source_commit']==rev and a['protocol']==run.LOCK and a['prior_results']==run.REF
          and a['prior_receipt_sha256']==run.RECEIPT_SHA and a['prior_verified']
          and a['passed'] and a['group_overlap']==0 and all(a[k]==v for k,v in run.ZERO.items())
          and a['train_graph_reads']==cache['train_rows']==driver.TRAIN
          and a['train_edges']==cache['train_edges'] and a['c_sha256']==cache['c_sha256']
          and a['metadata_sha256']==cache['metadata_sha256'] and a['flow_sha256']==cache['flow_sha256_expected']
          and a['b_rows']==cache['splits']['B']['n'] and a['c_rows']==driver.HELD
          and a['matched']==run.OBS and a['actual_exchanges']=={k:t['support']['matched']
                                                             for k,t in s['paths'].items()}
          and a['files']=={k:run.sha(view.data(k)) for k in run.FILES if k!='audit.json'}
          and not s['automatic_training'],'X audit or scope')
    b,c = (run.unpack(view.data(k)) for k in ('b_oof.jsonl.gz','held_train.jsonl.gz'))
    check(run.recount(b,c,cache,s['design'])==s and run.stats.report(s).encode()==view.data('report.md'),
          'X readback statistics differ')
    if run.RECEIPT in files:
        seal = view.json(run.RECEIPT)
        check(seal['passed'] and seal['recomputed'] and seal['source_commit']==rev
              and seal['protocol']==run.LOCK and seal['prior_results']==run.REF
              and seal['passes']==2 and seal['train_graphs_per_pass']==driver.TRAIN
              and seal['held_training_rows']==driver.HELD and seal['matched_diagnostic_rows']==run.OBS
              and len(seal['result_commit'])==40
              and all(seal[k]==v for k,v in run.ZERO.items() if k!='ordered_forward_calls')
              and seal['sha256']=={k:run.sha(view.data(k)) for k in run.FILES},'X receipt drift')


if __name__=='__main__':
    driver.MATCHED = run.OBS
    driver.main(run,verify)
