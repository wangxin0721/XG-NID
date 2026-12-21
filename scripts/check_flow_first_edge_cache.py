"""Local cached train-only construction and K replay binding. No model or ridge fits."""
from pathlib import Path
import sys
import torch

import flow_first_edge_preflight as run
import launch_flow_first_edge_preflight as launch
from xgnid import flow_first_edge as l


def check_cache(repo):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old,ref,estimates,summary5,archive,rows,n,meta = run.load_cache(repo)
    replay = [dict(sample_id=r['sample_id'],pred=None if r['pred'] is None else {
        m:{a:r['pred'][m][origin] for a,origin in l.PRIOR.items()} for m in l.k.j.WIDTH})
        for r in archive]
    run.check(launch.anchor(replay)==launch.ANCHOR,'K anchor binding')
    run.check(ref['coverage']['all']['incomplete']==0,'Requires original graphs')
    complete = torch.ones_like(n,dtype=torch.bool)
    inputs = run.history.identity(rows,n,meta,complete,old,ref)
    local,act,checks,counts = run.verify_support(
        inputs,n,meta,complete,n+1,estimates,summary5,archive)
    fit = inputs[3][inputs[4]>=0]==3
    rank = {}
    for i,name in enumerate(l.ARMS):
        x = local[fit,i]
        mean,scale = l.k.standardize(x)
        rank[name] = l.k.rank((x-mean)/scale)
    mask = inputs[3]==4
    recon = torch.tensor(inputs[2])==3
    return dict(protocol=run.LOCK,prior_results=run.REF,prior_receipt_sha256=run.RECEIPT_SHA,
                archived_decisions_sha256=launch.ANCHOR,
                train_rows=len(rows),train_edges=int(n.sum()),local_shape=list(local.shape),
                prior_C=len(archive),B_standardized_local_rank=rank,identity=checks['max_abs_error'],
                tolerance=l.k.edge.TOL,checked=checks['checked'],coverage_C=counts['C']['Recon'],
                active_C=int((act[mask].amax(1)>l.k.edge.ACTIVE).sum()),
                nine_recon_C=int((mask&recon&(n==9)).sum()),server_preflight=False,
                note='packet counts inferred from prior complete chains, raw graph and score checks pending',
                raw_graph_reads=0,probe_fits=0,model_updates=0,validation_reads=0,test_reads=0)


if __name__=='__main__':
    print(run.dump(check_cache(Path(sys.argv[1]).resolve())).decode(),end='')
