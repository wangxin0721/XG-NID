"""Optional offline structural check. No raw graph scan or fitting on this machine."""
from pathlib import Path
import sys
import torch

import flow_mean_preflight as run
from xgnid import flow_mean as j


def check_cache(repo):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit,reference,prior = run.history.previous(repo)
    seal,plan,archived,metric = run.previous(repo)
    _,positions = run.stage3.read_previous(repo)
    rows,n,meta = run.first.read_train(repo)
    run.check(reference['coverage']['all']['incomplete']==0 and
              run.sha(meta.numpy().tobytes())==seal['metadata_sha256'], 'Prior training support')
    complete = torch.ones_like(n,dtype=torch.bool)
    inputs = run.history.identity(rows,n,meta,complete,audit,reference)
    ids,_,_,folds,mapping,splits,actual,null,valid = inputs
    run.check(splits==plan and len(positions)==len(archived) and all(
              a['sample_id']==z['sample_id'] and a['donor']==z['donor'] for a,z in zip(positions,archived)),
              'Earlier training partitions')
    # Reuse only the archived C expectations. No B or classifier estimates here.
    c = folds==4
    mu = torch.zeros_like(actual)
    mu[c] = torch.tensor([[0. if v is None else v for v in r['expected']] for r in prior],
                         dtype=actual.dtype)
    length = torch.zeros_like(actual)
    for k in range(3):
        for size in range(2,20):
            mask = (n==size) & valid[:,k]
            if mask[c].any():
                length[mask,k] = (actual-null)[mask & (folds<3),k].mean()
    errors = run.check_estimates(inputs,n,complete,mu,length,prior,archived)
    c_donors = torch.where(c,mapping,-1)
    features,_,_,checks = j.construct(n,meta,complete,folds,c_donors,mu,length,valid)
    means = torch.tensor([[v['amplitude'][run.edge.ARMS.index('template')] if v else 0. for v in r['values']]
                          for r in positions if r['donor'] is not None],dtype=actual.dtype)
    run.edge.record_max(errors,'prior_template_amplitude',features[:,4,:3]-means)
    return dict(protocol=run.LOCK, prior_results=run.REF, training_ids=len(ids), training_edges=int(n.sum()),
                prior_C_rows=len(prior), C_feature_shape=list(features.shape), template_count=len(checks['templates']),
                prior_errors=errors, identities=checks['max_abs_error'], tolerance=run.edge.TOL,
                reference_macro=metric['macro'], reference_only=True, inputs='archived C means and training metadata',
                diagnostic_fits=0, raw_graph_reads=0, server_preflight=False, test_reads=0,
                validation_reads=0, model_updates=0)


if __name__ == '__main__':
    print(run.dump(check_cache(Path(sys.argv[1]).resolve())).decode(),end='')
