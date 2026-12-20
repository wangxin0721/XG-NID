"""Offline structure only. Pinned training metadata, no probe fitting or graph scan."""
from pathlib import Path
import sys

import torch

import flow_permutation_preflight as run
from xgnid import flow_permutation as k


def check_cache(repo):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit,ref,prior,summary4,archive,rows,n,meta = run.load_cache(repo)
    run.check(ref['coverage']['all']['incomplete']==0, 'Raw graph checks required')
    complete = torch.ones_like(n,dtype=torch.bool)
    inputs = run.prev.history.identity(rows,n,meta,complete,audit,ref)
    run.check(inputs[5]==summary4['splits'], 'Split or group drift')
    run.prev.verify_cohort(inputs,n,complete,prior,archive)
    local,peaks,_,technical = k.construct(n,meta,complete,inputs)
    # v1 verified all chains. Only the server rechecks the actual node counts.
    counts = run.stats.coverage_splits(inputs,n,n+1,complete,peaks)
    run.check_recon(counts['C'])
    check_max = technical['max_abs_error']
    # Compare the local construction against the original stage-four implementation.
    # Offsets in K0 and K1 never use the prior Flow estimates.
    length,_ = k.b.length_means(inputs[6]-inputs[7],n,inputs[3]<3)
    old = k.j.construct(n,meta,complete,inputs[3],inputs[4],length,length,inputs[-1])[0]
    k.edge.record_max(check_max,'J0_J1_features',local[:,:2]-old[:,:2])
    # Local block only. No original Flow82, classifier or C labels enter this rank calculation.
    fit = inputs[3][inputs[4]>=0]==3
    ranks = {}
    for j,arm in enumerate(k.ARMS):
        block = local[fit,j]
        mean,scale = k.standardize(block)
        ranks[arm] = k.rank((block-mean)/scale)
    return dict(protocol=run.LOCK,prior_results=run.REF,training_ids=len(rows),training_edges=int(n.sum()),
                local_shape=list(local.shape),max_abs_error=check_max,tolerance=k.edge.TOL,
                B_standardized_local_rank=ranks,rank_relative_tolerance=k.CUT,
                prior_C_ids=len(archive),matched_by_split={t:counts[t]['all']['matched'] for t in 'BC'},
                recon={t:counts[t]['Recon'] for t in counts},
                packet_counts='inferred only from earlier complete chains, server recheck required',
                raw_graph_reads=0,probe_fits=0,model_updates=0,validation_reads=0,test_reads=0,
                server_preflight=False)


if __name__=='__main__':
    print(run.dump(check_cache(Path(sys.argv[1]).resolve())).decode(),end='')
