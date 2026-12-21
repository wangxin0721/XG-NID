"""Local train-cache audit only. No graph, model, expectation, or diagnostic fit."""
from pathlib import Path
from collections import Counter
import sys

import torch

import flow_structure_preflight as run


def common_shape(rows):
    counts = Counter((r['scope']['key'][0], r['label']) for r in rows if r['label'] in (1, 3))
    keys = {k for k, _ in counts if counts[k, 1] and counts[k, 3]}
    pairs = [counts[k, 1]*counts[k, 3] for k in keys]
    return dict(rows=len(rows), mixed_strata=len(keys), web=sum(counts[k, 1] for k in keys),
                recon=sum(counts[k, 3] for k in keys), pairs=sum(pairs), largest=max(pairs, default=0))


def check_cache(repo):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old, ref, estimates, summary_l, archive, rows, n, meta = run.load_cache(repo)
    complete = torch.ones_like(n, dtype=torch.bool)
    inputs = run.history.identity(rows, n, meta, complete, old, ref)
    mapping, records, counts = run.support(inputs, n, meta, complete, estimates, summary_l, archive)
    held = torch.where(inputs[3] == 4)[0]
    replay = run.s.partners([r['sample_id'] for r in records], [r['group_id'] for r in records],
                            n[held], inputs[3][held])
    run.check(torch.equal(held[replay[replay >= 0]], mapping[held][replay >= 0]), 'C permutation')
    multi = [r for r in records if r['windows'] >= 2]
    support = dict(multi=common_shape(multi),
                   nine=common_shape([r for r in multi if r['windows'] == 9]),
                   other=common_shape([r for r in multi if r['windows'] != 9]),
                   single=common_shape([r for r in records if r['windows'] == 1]),
                   unseen_exact=common_shape([r for r in multi if not r['scope']['seen'][1]]),
                   unseen_coarse=common_shape([r for r in multi if not r['scope']['seen'][2]]))
    return dict(protocol=run.LOCK, prior_results=run.REF, prior_receipt_sha256=run.RECEIPT_SHA,
                C_support=support, multi_overlaps=run.stats.overlap(multi),
                prior_decisions_sha256=run.prior_launch.ANCHOR, train_rows=len(rows),
                train_edges=int(n.sum()), splits=inputs[5], group_overlap=0,
                metadata_sha256=old['metadata_sha256'], flow_sha256_expected=old['flow_sha256'],
                c_scope_sha256=run.scope_hash(records), C=counts['C']['all'], recon_C=counts['C']['Recon'],
                probe_sizes_B_C={k: list(v) for k, v in run.COUNTS.items()},
                train_cache_only=True, server_preflight=False,
                note='Complete chains inferred from locked L. Graph checks and N probes pending.',
                graph_reads=0, model_updates=0, validation_reads=0, test_reads=0, ridge_fits=0)


if __name__ == '__main__':
    print(run.dump(check_cache(Path(sys.argv[1]).resolve())).decode(), end='')
