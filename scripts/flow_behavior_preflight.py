"""Only the locked training cohort. No Ordered fitting or evaluation partitions."""
import argparse
import json
from pathlib import Path

import torch
from torch_geometric.data import Batch

import conditional_pair_inputs as inp
from conditional_pair_preflight import pack
from conditional_pair_inputs import sha
from dpti_replay import LABELS, check, dump, snapshot
from fixed_transition_archive import canonical_sha
from flow_behavior_metrics import full_coverage, summarize, report
from xgnid.flow_behavior import analyze, behavior, CHANNELS, PROBES, RIDGE
from xgnid.model import FLOW_TO_PACKET, PACKET_TO_FLOW, PACKET_TO_PACKET

OUT = 'flow_behavior_preflight_v1'
LOCK = '0f25fce7e2a07571559204b1c78ac3671ea8a2a2'
FILES = ['config.json','held_train.jsonl.gz','summary.json','report.md','audit.json']
TRAIN = 'frozen_train_features.pt'
GROUPS = 'train_oof.jsonl.gz'


def configuration(rev):
    return dict(source_commit=rev,protocol=LOCK,seed=42,split=inp.SPLIT,classes=LABELS,
                cohort=inp.COHORT,manifest=inp.MANIFEST,parameters_updated=0,
                train_ref=inp.REV,group_ref=inp.GROUPS,inputs={n:inp.SHA[n] for n in (TRAIN,GROUPS)},
                partitions=['train'],torch=str(torch.__version__),precision='float64',threads=1,
                fold='sha256(42|behavior-v1|group_id)[:16] mod 5',reference=[0,1,2],probe=3,holdout=4,
                predictor='raw Flow82 signed log1p + 128 fixed tanh features, within-length ridge',
                channels=list(CHANNELS),probes=list(PROBES),ridge=RIDGE,near_copy_r2=.999,
                frozen_graph_output_used=False,formal_training=False,automatic_training=False)


def read_train(repo):
    group = snapshot(repo,'origin',inp.GROUPS,'flow_hard_packet_v1_preflight',[GROUPS])
    src = snapshot(repo,'origin',inp.REV,'transition_pair_shuffle_s42_v1',[TRAIN])
    check(group.verified[GROUPS]['sha256']==inp.SHA[GROUPS] and
          src.verified[TRAIN]['sha256']==inp.SHA[TRAIN],'Training binding changed')
    train = src.tensor(TRAIN)
    source = train['binding']['source']
    check(source['split_id']==inp.SPLIT and source['backbone_seed']==42 and
          source['manifest_sha256']==inp.MANIFEST and source['frozen_c_sha256']==inp.FROZEN,'Training lineage')
    rows = [(r['sample_id'],r['group_id'],r['label']) for r in group.rows(GROUPS)]
    ids = train['ids']
    y = [int(x) for x in train['labels']]
    check(len(rows)==len(ids)==len(y)==len(set(ids))==107621 and
          canonical_sha(list(zip(ids,y)))==inp.COHORT and torch.bincount(torch.tensor(y)).tolist()==inp.COUNT
          and [(s,l) for s,_,l in rows]==list(zip(ids,y)) and len({g for _,g,_ in rows})==107575,
          'Training identity, group or label drift')
    n = train['features']['lengths'].long()
    # Restrict the model inputs to edge metadata. No classification vector or H2 coordinate.
    meta = train['features']['transitions'][:,64:71].contiguous()
    check(tuple(n.shape)==(107621,) and int(n.sum())==1063099 and tuple(meta.shape)==(1063099,7),
          'Training edges')
    return rows,n,meta


def batch_inputs(batch, lengths, meta):
    src,dst,metadata,count,stats = inp.chronological_edges(batch)
    check(not stats['cross_flow_links'] and torch.equal(lengths,torch.as_tensor(count))
          and torch.equal(meta[:,:6],torch.from_numpy(metadata)), 'Original graph edges or metadata changed')
    owner = batch['packet'].batch
    first,last = torch.from_numpy(src),torch.from_numpy(dst)
    flags = torch.zeros(len(first),dtype=torch.bool)
    flags[:-1] = (last[:-1]==first[1:]) & (owner[first[:-1]]==owner[first[1:]])
    check(torch.equal(meta[:,6],flags.to(meta.dtype)), 'Continuity changed')
    nodes = batch['packet'].ptr.diff()
    check(bool((nodes>=1).all()) and bool((nodes<=20).all()), 'Packet count')
    check(torch.equal(batch['flow'].batch,torch.arange(len(lengths))), 'Expected exactly one Flow per graph')
    flow = batch['flow'].x
    check(flow.shape==(len(lengths),82) and torch.isfinite(flow).all(),'Malformed Flow')
    # Unique forward links spanning all m-1 positions imply an intact chain.
    return flow.double(), lengths==nodes-1


def relation_support(batch):
    """Count the actual neighbors in each GAT softmax, including empty targets."""
    support = {}
    for rel in (FLOW_TO_PACKET, PACKET_TO_FLOW, PACKET_TO_PACKET):
        src, dst = batch[rel].edge_index
        owner, target = batch[rel[0]].batch, batch[rel[2]].batch
        check(torch.equal(owner[src],target[dst]), 'Cross-graph relation')
        deg = torch.bincount(dst,minlength=len(target))
        support['/'.join(rel)] = torch.bincount(deg.clamp_max(2),minlength=3)
    return support


def original(graphs,n,meta):
    flows, intact = [],[]
    topology = {}
    offset = 0
    for start in range(0,len(graphs.rows),128):
        rows = graphs.rows[start:start+128]
        b = Batch.from_data_list([graphs.load(r) for r in rows])
        check(list(b.sample_id)==[r['sample_id'] for r in rows], 'Original graph order')
        lengths = n[start:start+len(rows)]
        end = offset+int(lengths.sum())
        flow,complete = batch_inputs(b,lengths,meta[offset:end])
        for rel, histogram in relation_support(b).items():
            topology[rel] = topology.get(rel,0)+histogram
        flows.append(flow)
        intact.append(complete)
        offset = end
        if start%8192==0 or graphs.reads==len(graphs.rows):
            print('Checked train graphs',graphs.reads,'/',len(graphs.rows),flush=True)
    check(graphs.reads==len(graphs.rows) and offset==len(meta),'Incomplete graph pass')
    counts = {k:dict(zip(('zero','one','multiple'),v.tolist())) for k,v in topology.items()}
    return torch.cat(flows),torch.cat(intact),counts


def compute(repo, rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,n,meta = read_train(repo)
    graphs = inp.TrainingGraphs(repo,rows)
    flow,complete,topology = original(graphs,n,meta)
    ids, groups, labels = zip(*rows)
    actual,null,_ = behavior(meta,n,complete)
    support = full_coverage(n,complete,labels,actual-null)
    print('Training-only closed-form diagnostics',support['all'],flush=True)
    held,plan = analyze(ids,groups,labels,flow,n,meta,complete)
    stats = dict(coverage=support,relation_in_degrees=topology,plan=plan,held=summarize(held))
    check(stats['held']['held_rows']==plan['splits']['C']['n'] and
          stats['held']['subsets']['all']['probes']['n']==plan['splits']['C']['matched'],'C alignment')
    files = {'config.json':dump(configuration(rev)), 'held_train.jsonl.gz':pack(held),
             'summary.json':dump(stats),'report.md':report(stats).encode()}
    audit = dict(passed=True,source_commit=rev,protocol=LOCK,train_graph_reads=graphs.reads,
                 cohort_sha256=inp.COHORT,flow_sha256=sha(flow.numpy().tobytes()),
                 metadata_sha256=sha(meta.numpy().tobytes()),group_overlap=0,
                 reference_ridge_fits=len(CHANNELS),diagnostic_ridge_fits=len(PROBES),
                 ordered_forward_calls=0,model_updates=0,validation_reads=0,test_reads=0,
                 formal_predictions_changed=0,automatic_training=False,
                 files={k:sha(v) for k,v in files.items()})
    files['audit.json'] = dump(audit)
    return files


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo',type=Path)
    parser.add_argument('rev')
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    payload = compute(args.repo,args.rev)
    args.out.mkdir()
    for k,v in payload.items():
        (args.out/k).write_bytes(v)
