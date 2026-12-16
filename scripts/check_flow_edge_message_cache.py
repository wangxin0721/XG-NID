"""Optional local check on pinned train metadata and synthetic node inputs, no new probes."""
from collections import Counter
from pathlib import Path
import sys

import torch
from torch_geometric.data import Batch

import audit_flow_behavior_paths as paths
import flow_edge_message as run
from xgnid import flow_edge_message as msg
from xgnid import flow_edge_deviation as edge


def synthetic_batch():
    rng = torch.Generator().manual_seed(42)
    graphs, messages = [], {}
    for n in (0,1,2,3,4,7,19):
        g = paths.chain(n+1,rng)
        g.sample_id = 'synthetic-'+str(n)
        graphs.append(g)
        if n >= 2:
            x = torch.randn(1,n,3,dtype=torch.double,generator=rng)
            x[:,0,2] = 0
            if n == 2:
                x[:,:,2] = 0
            code = torch.tensor([[1 if i%2 == 0 else 2 for i in range(n)]])
            messages[g.sample_id] = msg.encode(torch.stack((x,x.abs()),-1),msg.geometry(code))[0][0]
    return Batch.from_data_list(graphs), messages


def run_local(repo):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior, summary, _ = run.previous.previous(repo)
    seal, archived = run.read_previous(repo)
    rows, n, meta = run.first.read_train(repo)
    run.check(summary['coverage']['all']['incomplete'] == 0 and
              run.sha(meta.numpy().tobytes()) == seal['metadata_sha256'], 'Prior chains or metadata')
    complete = torch.ones_like(n,dtype=torch.bool)
    ids, groups, y, folds, mapping, plan, *_ = run.previous.identity(rows,n,meta,complete,prior,summary)
    for i, row in zip(torch.where(folds==4)[0].tolist(), archived):
        j = int(mapping[i])
        run.check((ids[i],groups[i],y[i],int(n[i]),ids[j] if j>=0 else None) ==
                  tuple(row[k] for k in ('sample_id','group_id','label','windows','donor')), 'C alignment')
    counts = {'B':Counter(), 'C':Counter()}
    for size, idx, block in edge.blocks(meta,n,complete):
        code = block[:,:,:4].argmax(2)
        for i, codes in zip(idx.tolist(), code.tolist()):
            if mapping[i] < 0:
                continue
            arm = counts['B' if folds[i] == 3 else 'C']
            order = msg.permutation(ids[i], codes)
            run.check(sorted(order) == list(range(size)) and [codes[k] for k in order] == codes and
                      (size == 2 or order[0] == 0), 'Permutation crosses directions or masks')
            moved = sum(k!=j for j,k in enumerate(order))
            arm.update(dict(matched=1,permutable=int(moved>0),moved_edges=moved,edges=size))
    run.check(all(plan[k]['matched']==v['matched'] for k,v in counts.items()),'Count drift')
    path = run.path_check(run.packet_encoder(repo), *synthetic_batch())
    return dict(protocol=run.LOCK, prior_commit=run.REF, checkpoint=run.SHA['base_C.pt'],
                training_ids=len(ids), train_edges=int(n.sum()), held_ids=len(archived), split=counts,
                synthetic_path=path, torch=str(torch.__version__), graph_reads=0, diagnostic_fits=0,
                model_updates=0, validation_reads=0, test_reads=0, server_preflight=False)


if __name__ == '__main__':
    print(run.dump(run_local(Path(sys.argv[1]).resolve())).decode(),end='')
