"""Use the shared two-pass CPU driver and verify W from each pinned GitHub snapshot."""
import json

from dpti_replay import check
import launch_flow_edge_deviation as driver
import wr_bidirectional as run


def verify(view, files, rev):
    check(all(view.data(k)==value for k,value in files.items()), 'W bytes changed')
    cfg, audit, s = (view.json(k+'.json') for k in ('config','audit','summary'))
    cache = json.loads(run.CACHE.read_bytes())
    check(cfg==run.configuration(rev) and cfg['train_only'] and not cfg['formal_training']
          and audit['source_commit']==rev and audit['protocol']==run.LOCK
          and audit['prior_results']==run.REF and audit['prior_receipt_sha256']==run.RECEIPT_SHA
          and audit['passed'] and audit['prior_verified'] and audit['group_overlap']==audit['isolated_overlap']==0
          and all(audit[k]==v for k,v in run.ZERO.items())
          and audit['files']=={k:run.sha(view.data(k)) for k in run.FILES if k!='audit.json'}
          and audit['train_graph_reads']==driver.TRAIN==cache['train_rows']
          and audit['train_edges']==cache['train_edges'] and audit['c_sha256']==cache['c_sha256']
          and audit['flow_sha256']==cache['flow_sha256_expected']
          and audit['metadata_sha256']==cache['metadata_sha256']
          and audit['b_rows']==cache['splits']['B']['n'] and audit['c_rows']==driver.HELD
          and audit['matched']==run.COUNTS[3] and audit['paired']==run.COUNTS[2]
          and s['replay']['counts']==list(run.COUNTS) and not s['decision']['automatic_training'],
          'W binding or scope')
    b,c = (run.V.U.T.unpack(view.data(k)) for k in ('inner_b.jsonl.gz','held_train.jsonl.gz'))
    check(run.summarize(b,c,s['design'],s['replay'],cache)==s and
          run.stats.report(s).encode()==view.data('report.md'), 'W score recount mismatch')
    if run.RECEIPT in files:
        seal = view.json(run.RECEIPT)
        check(seal['passed'] and seal['recomputed'] and seal['source_commit']==rev
              and seal['protocol']==run.LOCK and seal['prior_results']==run.REF
              and seal['passes']==2 and seal['train_graphs_per_pass']==driver.TRAIN
              and seal['held_training_rows']==driver.HELD and seal['matched_diagnostic_rows']==run.COUNTS[3]
              and all(seal[k]==v for k,v in run.ZERO.items() if k!='ordered_forward_calls')
              and seal['sha256']=={k:run.sha(view.data(k)) for k in run.FILES}, 'W receipt drift')


if __name__=='__main__':
    driver.MATCHED = run.COUNTS[3]  # unique W/R endpoints, not pair count
    driver.main(run,verify)
