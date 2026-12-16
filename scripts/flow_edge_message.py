"""Train-only paired probes plus a separate, zero-update test of the real Packet value path."""
import argparse
from collections import Counter
import hashlib
import io
from pathlib import Path

import torch
from torch_geometric.data import Batch

import flow_edge_deviation as previous
import flow_edge_diagnostics as old_stats
import flow_behavior_preflight as first
from conditional_pair_preflight import pack
from conditional_pair_inputs import sha, SHA, REV, chronological_edges, TrainingGraphs
from dpti_replay import check, dump, snapshot
from xgnid import flow_behavior as b, flow_edge_deviation as edge, flow_edge_message as msg
from xgnid.attention_operator_pair import OperatorClassifier
from xgnid.joint_cross_layer_query import JointCrossLayerQueryClassifier

LOCK = 'ce3b83fccd0eab7d575c97c1f5f7f52962730c56'
BASE = '3302f28eca609d15b6ffa8c779def49b809ff3a4'
REF = 'fb3552f36e3db091fe3b7f9c838915e64a6a6d42'
FOLDER = 'flow_edge_deviation_v1_ha1_01pi'
RECEIPT = previous.RECEIPT
RECEIPT_SHA = '174e16fe8b57e628218ffd4d751f203ea043e8510b403a76b0b18920191b210f'
OUT = 'flow_edge_message_v1'
FILES = previous.FILES


def configuration(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=BASE, prior_results=REF,
                prior_dir=FOLDER, prior_receipt_sha256=RECEIPT_SHA, dataset=first.configuration(BASE),
                arms=list(msg.ARMS), primary_controls=list(msg.PRIMARY), fixed=list(msg.REPLAY),
                channels=list(b.CHANNELS), common=114, additional=dict(mean=3, shuffled=33, local=33),
                basis=['constant','position','square','source','destination','product'],
                placement='sha256 by ID and edge within direction and timing mask, cyclic',
                path=dict(checkpoint=REV, sha256=SHA['base_C.pt'], h1_to_h2=True, inputs=36,
                          outputs=64, graphs_per_length=2, seed=42, precision='float32', optimizer=False),
                ridge=b.RIDGE, bootstrap=dict(groups='receiver', seed=42, draws=1000),
                atol=edge.TOL, descriptive_difference=edge.ACTIVE, train_only=True,
                repeated_training_holdout=True, automatic_training=False)


def read_previous(repo):
    view = snapshot(repo, 'origin', REF, FOLDER, FILES+[RECEIPT])
    check(sha(view.data(RECEIPT)) == RECEIPT_SHA, 'Unexpected position receipt')
    seal, audit, cfg = (view.json(k) for k in (RECEIPT, 'audit.json', 'config.json'))
    expected = previous.configuration(BASE)
    expected['dataset']['torch'] = cfg['dataset']['torch']
    check(cfg == expected and seal['passed'] and seal['recomputed'] and
          seal['protocol'] == audit['protocol'] == previous.LOCK and
          seal['source_commit'] == audit['source_commit'] == BASE and
          seal['sha256'] == {k:sha(view.data(k)) for k in FILES} and
          audit['files'] == {k:sha(view.data(k)) for k in FILES if k != 'audit.json'} and
          audit['passed'] and audit['prior_reproduced'] and audit['train_graph_reads'] == 107621 and
          audit['test_reads'] == audit['validation_reads'] == audit['model_updates'] == 0, 'Prior audit')
    records = view.rows('held_train.jsonl.gz')
    old_stats.verify(records)
    check(len(records) == 21640 and sum(r['pred'] is not None for r in records) == 13432, 'Prior counts')
    return audit, records


def check_replay(rows, expected):
    check(len(rows) == len(expected), 'Prior C rows')
    old_stats.verify(rows)
    errors = {}
    for row, ref in zip(rows, expected):
        check({k:v for k,v in row.items() if k != 'values'} ==
              {k:v for k,v in ref.items() if k != 'values'}, 'Prior ID, donor, label or prediction drift')
    observed = old_stats.arrays([r for r in rows if r['pred']])
    reference = old_stats.arrays([r for r in expected if r['pred']])
    for key, a, b0 in zip(('mse','amplitude','changed'), observed[3:], reference[3:]):
        edge.record_max(errors, key, torch.from_numpy(a-b0))
    return errors


def sample_ids(records):
    counts, wanted = Counter(), []
    for row in records:
        n = row['windows']
        if counts[n] < 2 and row['complete'] and (n < 2 or row['donor'] is not None):
            wanted.append(row['sample_id'])
            counts[n] += 1
    return wanted


class TrainingSample(TrainingGraphs):
    """Keep a tiny, ID-selected batch from the existing graph pass. Never read another split."""
    def __init__(self, repo, rows, wanted):
        super().__init__(repo, rows)
        self.keep, self.samples = set(wanted), {}

    def load(self, row):
        graph = super().load(row)
        if row['sample_id'] in self.keep:
            self.samples[row['sample_id']] = graph
        return graph


def packet_encoder(repo):
    name = 'base_C.pt'
    view = snapshot(repo, 'origin', REV, 'conditional_complement_v1/source_checkpoints/seed42', [name])
    raw = view.data(name)
    check(sha(raw) == SHA[name], 'Base C digest')
    state = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)['model_state']
    base = OperatorClassifier('GAT', seed=42)
    frozen = JointCrossLayerQueryClassifier(base.flow_encoder, base.packet_encoder, base.fusion, 'flow')
    frozen.load_state_dict(state, strict=True)
    return frozen.packet_encoder.requires_grad_(False).eval()


def fingerprint(encoder):
    h = hashlib.sha256()
    for key, value in sorted(encoder.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def path_check(encoder, batch, messages):
    ids = list(batch.sample_id)
    src, dst, _, count, stats = chronological_edges(batch)
    src, dst = torch.from_numpy(src), torch.from_numpy(dst)
    lengths = torch.tensor(count)
    check(len(set(ids)) == len(ids) and not stats['cross_flow_links']
          and not stats['duplicate_forward_links'] and torch.equal(lengths, batch['packet'].ptr.diff()-1)
          and torch.equal(batch['packet'].batch[src], torch.repeat_interleave(torch.arange(len(ids)), lengths)),
          'Invalid Packet path batch')
    check(set(messages) == {sid for sid,n in zip(ids,count) if n >= 2} and
          all(messages[sid].shape == (int(n),36) for sid,n in zip(ids,count) if n >= 2),
          'Missing edge messages')
    x = torch.cat([messages[sid] if n >= 2 else torch.zeros(int(n),36, dtype=torch.double)
                   for sid,n in zip(ids,count)])
    short = lengths[batch['packet'].batch] < 2
    check(short.any() and (~short).any() and not x[short[dst]].any(), 'No short-chain control')
    before = fingerprint(encoder)
    check(not any(p.requires_grad for p in encoder.parameters()), 'Packet path must be frozen')
    adapter = msg.PacketInjection()
    baseline = encoder(batch)['packet'].detach()
    zero = adapter(encoder,batch,src,dst,x)
    check(torch.equal(zero, baseline), 'Zero residual drift')
    zero.square().mean().backward()
    grad = adapter.projection.weight.grad
    check(grad is not None and torch.isfinite(grad).all() and grad.norm() > 0, 'Missing value projection gradient')
    with torch.no_grad():
        # An opened test copy is not an optimizer step and is never used by the probes.
        adapter.projection.weight.copy_(torch.randn(64,36,generator=torch.Generator().manual_seed(42))/6)
        changed = adapter(encoder,batch,src,dst,x)
        diff = (changed-baseline).abs()
        check(torch.isfinite(diff).all() and not diff[short].any() and diff.max() > 0,
              'No response or short-flow spill')
        check(torch.equal(encoder(batch)['packet'], baseline) and before == fingerprint(encoder)
              and all(p.grad is None for p in encoder.parameters()), 'Encoder or BN changed')
    return dict(passed=True, graphs=len(ids), sample_ids=ids, lengths=count.tolist(),
                effective_edges=int(lengths[lengths>=2].sum()), projection_parameters=grad.numel(),
                grad_norm=float(grad.norm()), zero_max_abs=float((zero.detach()-baseline).abs().max()),
                short_max_abs=float(diff[short].max()), open_max_abs=float(diff.max()),
                frozen_bn_sha256=before, frozen_bn_unchanged=True, optimizer_steps=0)


def diagnose(flow, n, meta, complete, inputs, prior, columns, archived, wanted):
    ids, _, labels, folds, mapping, _, actual, null, valid = inputs
    replay, audit = previous.diagnose(flow, n, meta, complete, inputs, prior, columns)
    errors = check_replay(replay, archived)
    del replay
    print('Reproduced all eight prior probes, IDs, masks and per-channel diagnostics', flush=True)
    mu = b.fit_behavior(flow, n, actual-null, valid, folds)[0]
    features, counts, movement, captured, checks = msg.construct(flow,n,meta,complete,inputs,mu,wanted)
    checks.update(prior_errors=errors, prior_probes=len(edge.ARMS),
                  prior_fits=audit['position_fits'], tolerance=edge.TOL)
    check(checks['position_fits'] == len(audit['position_fits']), 'Position fit count')
    match = mapping >= 0
    fit, evaluate = folds[match] == 3, folds[match] == 4
    logged = flow.sign()*flow.abs().log1p()
    common = torch.cat((logged,torch.nn.functional.one_hot(n,20).double(),valid.double(),null,mu,actual-null),1)
    pred = msg.probes(common[match], features, fit, evaluate, torch.as_tensor(labels)[match][fit])
    names = msg.ARMS+msg.REPLAY
    samples = iter(zip(pred.tolist(), counts[evaluate].tolist(), movement[evaluate].tolist()))
    out = []
    for row in archived:
        record = {k:row[k] for k in ('sample_id','group_id','label','complete','windows','donor','seen')}
        record.update(pred=None, permutable_edges=None, movement=None)
        if row['donor'] is not None:
            decisions, changed, moves = next(samples)
            p = dict(zip(names, decisions))
            check(all(p['mean.'+k] == row['pred'][k] for k in msg.SOURCES if k != 'separate'),
                  'Reconstructed mean decisions differ')
            record.update(pred=p, permutable_edges=changed, movement=moves)
        out.append(record)
    check(next(samples,None) is None, 'Prediction count drift')
    # Per-channel absolute means must also match, even when the prediction did not change.
    original = old_stats.arrays([r for r in archived if r['pred']])[4]
    for j, k in enumerate(msg.SOURCES):
        if k != 'separate':
            edge.record_max(errors, 'mean.'+k, features[evaluate,j,1,:3] -
                            torch.from_numpy(original[:,:,edge.ARMS.index(k)]))
    return out, checks, captured


def compute(repo, rev):
    from flow_edge_message_stats import summarize, report
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    audit, reference, prior = previous.previous(repo)
    seal, archived = read_previous(repo)
    wanted = sample_ids(archived)
    rows,n,meta = first.read_train(repo)
    graphs = TrainingSample(repo,rows,wanted)
    flow,complete,topology = first.original(graphs,n,meta)
    check(sha(flow.numpy().tobytes()) == audit['flow_sha256'] == seal['flow_sha256']
          and sha(meta.numpy().tobytes()) == seal['metadata_sha256'] and
          topology == reference['relation_in_degrees'], 'Graph or field drift')
    inputs = previous.identity(rows,n,meta,complete,audit,reference)
    records, technical, captured = diagnose(flow,n,meta,complete,inputs,prior,
                                             reference['plan']['single_columns'],archived,wanted)
    batch = Batch.from_data_list([graphs.samples[k] for k in wanted])
    check(list(batch.sample_id) == wanted, 'Receiver batch order')
    path = path_check(packet_encoder(repo),batch,captured)
    print('Frozen Packet path checked. Recounting train-only paired decisions.', flush=True)
    summary = dict(splits=inputs[5], structure=technical, packet_path=path, held=summarize(records))
    files = {'config.json':dump(configuration(rev)), 'held_train.jsonl.gz':pack(records),
             'summary.json':dump(summary), 'report.md':report(summary).encode()}
    result = dict(passed=True, source_commit=rev, protocol=LOCK, train_graph_reads=graphs.reads,
                  metadata_sha256=seal['metadata_sha256'], flow_sha256=seal['flow_sha256'],
                  prior_receipt_sha256=RECEIPT_SHA, prior_reproduced=True, group_overlap=0,
                  position_ridge_fits=technical['position_fits'], probe_fits=len(msg.ARMS),
                  fixed_replays=len(msg.REPLAY), packet_path_checked=True, ordered_forward_calls=0,
                  model_updates=0, validation_reads=0, test_reads=0, formal_predictions_changed=0,
                  automatic_training=False, files={k:sha(v) for k,v in files.items()})
    files['audit.json'] = dump(result)
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', type=Path)
    parser.add_argument('rev')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = compute(args.repo,args.rev)
    args.out.mkdir()
    for name, payload in result.items():
        (args.out/name).write_bytes(payload)
