"""Frozen-path checks on synthetic chains plus training-cache coverage only."""
import gzip
import io
import json
from pathlib import Path
import torch
from torch_geometric.data import Batch, HeteroData
from conditional_pair_inputs import REV, SHA, sha, snapshot, check
from xgnid.attention_operator_pair import OperatorClassifier
from xgnid.model import FLOW_TO_PACKET as FP, PACKET_TO_FLOW as PF, PACKET_TO_PACKET as PP
from xgnid.joint_cross_layer_query import JointCrossLayerQueryClassifier
from xgnid.conditional_pair import Correction, four_scores, mixed


def chain(n, generator):
    g = HeteroData()
    g['flow'].x = torch.randn(1,82,generator=generator)
    g['packet'].x = torch.randn(n,1500,generator=generator)
    x = torch.arange(n)
    g[FP].edge_index = torch.stack((x*0, x))
    g[FP].edge_attr = torch.stack((x%2, x+8, x+4, x*2),1).float()
    g[PF].edge_index = g[FP].edge_index.flip(0)
    g[PF].edge_attr = g[FP].edge_attr.clone()
    forward = torch.stack((x[:-1], x[1:]))
    g[PP].edge_index = torch.cat((forward, forward.flip(0)),1)
    g[PP].edge_attr = (x[1:].repeat(2).float()+1).view(-1,1)
    return g


def probe(model):
    gen = torch.Generator().manual_seed(20261215)
    batch = Batch.from_data_list([chain(n, gen) for n in (1,2,3,6)])
    packet = model.packet_encoder
    check(all(not m.training for m in model.modules()), 'Expected eval')
    result = {}
    with torch.no_grad():
        before = packet(batch)['packet']
        for rel, key in [(FP,'contain_only'), (PP,'link_only'), (PF,'reverse_only')]:
            alt = batch.clone()
            alt[rel].edge_attr = 7*alt[rel].edge_attr+3
            diff = (packet(alt)['packet']-before).abs()
            result[key] = [float(t.max()) for t in diff.split([1,2,3,6])]
        for side, target, encoder in [('flow','packet',packet),('packet','flow',model.flow_encoder)]:
            alt = batch.clone()
            alt[side].x.zero_()
            diff = (encoder(alt)[target]-encoder(batch)[target]).abs()
            result[side+'_to_'+target+'_h2'] = [float(t.max()) for t in diff.split(
                [1,2,3,6] if target=='packet' else [1]*4)]
        check(not any(result['contain_only']) and not any(result['link_only'][:2]),'Singleton response')
        check(max(result['flow_to_packet_h2'])>0 and max(result['packet_to_flow_h2'])>0, 'Missing path')
    # Differentiate only a disposable copy of the original relation.
    from copy import deepcopy
    conv = deepcopy(packet.convs2.convs[FP]).requires_grad_(True)
    a = torch.randn(4,64,generator=gen)
    b = torch.randn(12,64,generator=gen)
    out, (_, attention) = conv((a,b), batch[FP].edge_index, batch[FP].edge_attr,
                               return_attention_weights=True)
    out.square().mean().backward()
    norms = {name: float(p.grad.norm()) if p.grad is not None else None for name,p in conv.named_parameters()}
    check(bool((attention==1).all()) and norms['lin_src.weight']>0 and norms['lin_edge.weight']==0,
          'Unexpected GAT behavior')
    result['contain_attention_min_max'] = [float(attention.detach().min()),float(attention.detach().max())]
    result['contain_gradient_norms'] = norms
    result['contain_zero_grad_params'] = sum(p.numel() for k,p in conv.named_parameters() if norms[k]==0)
    result['contain_params'] = sum(p.numel() for p in conv.parameters())
    result['bn_eps'] = packet.bns2['packet'].eps
    head = Correction()
    f, x, lens = torch.randn(2,64,generator=gen), torch.randn(8,70,generator=gen), torch.tensor([4,4])
    q = torch.randn(1,64,generator=gen)
    def gap(z):
        return mixed(four_scores(head.live,*head.live.encode(f,z,lens),q))
    delta = gap(x)
    diff = (delta-gap(x[[2,3,0,1,5,4,7,6]])).abs().item()
    check(diff<1e-5 and abs(delta.item())>1e-5,'Window permutation probe')
    result.update(g3_initial_mixed_gap=delta.item(),g3_permuted_gap_abs_change=diff)
    return result


def run(repo):
    torch.set_num_threads(1)
    name = 'base_C.pt'
    view = snapshot(repo,'origin',REV,'conditional_complement_v1/source_checkpoints/seed42',[name])
    raw = view.data(name)
    check(sha(raw)==SHA[name], 'Original seed42 C weights')
    weights = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)['model_state']
    base = OperatorClassifier('GAT', seed=42)
    model = JointCrossLayerQueryClassifier(base.flow_encoder,base.packet_encoder,base.fusion,'flow')
    model.load_state_dict(weights,strict=True)
    model.requires_grad_(False).eval()
    result = probe(model)
    check(all(p.grad is None for p in model.parameters()), 'Frozen gradient')
    from flow_behavior_preflight import read_train, full_coverage, behavior
    from xgnid.flow_behavior import fold
    from collections import Counter
    prior = 'e03cd4ba65ebd49bea2318a01b74a853e52b45f9'
    evidence = snapshot(repo,'origin',prior,'packet_temporal_specialization_v1',
                        ['coverage/train.jsonl.gz','coverage/train_receipt.json'])
    payload = evidence.data('coverage/train.jsonl.gz')
    check(sha(payload)==evidence.json('coverage/train_receipt.json')['sha256'],'Historical coverage')
    lines = list(map(json.loads,gzip.decompress(payload).splitlines()))
    by_id = {r['sample_id']:r for r in lines}
    rows, lengths, meta = read_train(repo)
    check(len(rows)==len(lines)==len(by_id),'Unique sample IDs')
    intact = []
    for (sid, _, y), n in zip(rows,lengths.tolist()):
        r = by_id[sid]
        check((r['label'],r['valid_links'])==(y,n) and
              sum(r['segment_lengths'])==r['nodes'] and
              sum(max(0,m-1) for m in r['segment_lengths'])==n,'Coverage alignment')
        intact.append(n+1==r['nodes'] and len(r['segment_lengths'])==1)
    complete = torch.tensor(intact)
    a,b,_ = behavior(meta,lengths,complete)
    coverage = full_coverage(lengths,complete,[r[2] for r in rows],a-b)
    return dict(source=REV,checkpoint=SHA[name],torch=str(torch.__version__),synthetic_nodes=[1,2,3,6],
                result=result,optimizer_updates=0,real_graph_reads=0,validation_reads=0,test_reads=0,
                cache_only=True,train_coverage_source=prior,train_coverage_sha256=sha(payload),
                fold_sizes=dict(sorted(Counter(fold(r[1]) for r in rows).items())),coverage=coverage)


if __name__=='__main__':
    import sys
    print(json.dumps(run(Path(sys.argv[1]).resolve()),indent=2))
