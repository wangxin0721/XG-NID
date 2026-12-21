"""Train archive only. No graph or predictor evaluation on the desktop."""
from pathlib import Path
import sys

import torch

from check_flow_structure_cache import common_shape
import flow_context_source_preflight as run


def support_counts(records):
    def count(part):
        ok = [r for r in part if r['shape_donor'] is not None]
        return dict(full=common_shape(part), matched=common_shape(ok), missing=len(part)-len(ok),
                    same_donor=sum(r['shape_donor'] == r['donor'] for r in ok))
    multi = [r for r in records if r['windows'] >= 2]
    return dict(multi=count(multi), single=count([r for r in records if r['windows'] == 1]),
                nine=count([r for r in multi if r['windows'] == 9]),
                other=count([r for r in multi if r['windows'] != 9]),
                mixed_B=count([r for r in multi if r['scope']['mixed_B']]),
                unseen_exact=count([r for r in multi if not r['scope']['seen'][1]]),
                unseen_coarse=count([r for r in multi if not r['scope']['seen'][2]]))


def check_cache(repo):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, result_n, archive_n = run.load_cache(repo)
    old, ref, estimates, result_l, archive_l, rows, n, meta = data
    complete = torch.ones_like(n, dtype=torch.bool)
    inputs = run.prior.history.identity(rows, n, meta, complete, old, ref)
    mapping, shape, records, counts = run.support(inputs, n, meta, complete, estimates, result_l,
                                                  archive_l, result_n, archive_n)
    check = run.check
    eligible = shape >= 0
    check(torch.equal(n[eligible], n[shape[eligible]]) and (inputs[3][eligible] == 4).all()
          and (mapping[eligible] >= 0).all(), 'C shape rotation order')
    return dict(protocol=run.LOCK, prior_results=run.REF, prior_receipt_sha256=run.RECEIPT_SHA,
                columns=run.configuration('cache')['column_sha256'], C_support=support_counts(records),
                train_rows=len(rows), train_edges=int(n.sum()), splits=inputs[5], group_overlap=0,
                metadata_sha256=old['metadata_sha256'], flow_sha256_expected=old['flow_sha256'],
                c_scope_sha256=run.prior.scope_hash(records), shape_donor_sha256=run.donor_hash(records),
                C=counts['C']['all'], recon_C=counts['C']['Recon'], matched_shape=int(eligible.sum()),
                train_cache_only=True, server_preflight=False,
                note='Complete chains inferred from N and L. Server graph checks and P probes pending.',
                graph_reads=0, model_updates=0, validation_reads=0, test_reads=0, ridge_fits=0)


if __name__ == '__main__':
    print(run.dump(check_cache(Path(sys.argv[1]).resolve())).decode(), end='')
