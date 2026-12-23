"""Z0-Z6. CPU, no fitting. The only graph decoder is the pinned train-only reader."""
from collections import defaultdict
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch_geometric
from torch_geometric.data import Batch

import conditional_pair_inputs as inp
from conditional_pair_inputs import sha
import flow_behavior_preflight as history
from dpti_replay import check, dump, snapshot, LABELS
from xgnid.attention_operator_pair import OperatorClassifier
from xgnid.joint_cross_layer_query import JointCrossLayerQueryClassifier
from xgnid.flow_behavior import fold
from xgnid.short_payload import Blocks
from xgnid.packet_content import COLUMNS
from xgnid.directional_loo import DirectionalLOO, extras
import directional_loo_checks as probe
from directional_loo_observe import inspect_batch
import directional_loo_stats as stats

OUT = 'directional_loo_v1'
LOCK = 'eaee32f5724af823bcca5fcc33fc4b8de913c076'
BASE = '27cd2cac58e0eccca42bd91f1954ff93c3dc3007'
Y_LOCK = '104d1c6968bef38a8ab51882a43f91175d7464ec'
REF = 'd444646f2362dd6b9753d9e2d97a130ddf3de59d'
FIRST = 'c780cd19be8871eb47561e1bf2abfdccc5f72413'
RECEIPT_SHA = 'b939f58daa4ddd36b2864fd646970f50a2d443349d8c608548c7654ee9ee007d'
COLUMN_SHA = '76c91ddb6f8e68e129f445e22ad861f124179dcfcf087949d4be2e695873da58'
DOCS = Path(__file__).resolve().parents[1]/'docs'
RECEIPT = 'publication/github_audit.json'
EVIDENCE = 'evidence.csv.gz'
FILES = ['config.json', EVIDENCE, 'mechanics.json', 'summary.json', 'report.md', 'audit.json']
TIMING = 'timing.json'
ZERO = dict(model_updates=0, validation_reads=0, test_reads=0, formal_predictions_changed=0,
            formal_training=False, automatic_training=False)
TOPOLOGY = {'flow/contain/packet':[0,1170720,0], 'packet/rev_contain/flow':[0,15191,92430],
            'packet/link/packet':[15191,184860,970669]}
BATCH = 128


def cache():
    return json.loads((DOCS/'packet_content_preflight_v1_cache.json').read_bytes())


def configuration(rev):
    locked = cache()
    fields = json.loads((DOCS/'flow_context_source_preflight_v1_columns.json').read_bytes())
    check(sha('|'.join(fields).encode()) == COLUMN_SHA and len(fields) == 82 and
          LABELS == stats.CLASSES and inp.COUNT == stats.COHORT and stats.MODES == probe.MODES,
          'Locked schema')
    return dict(source_commit=rev, protocol=LOCK, prior_source=BASE, prior_protocol=Y_LOCK,
                prior_snapshot=FIRST, prior_results=REF, prior_receipt_sha256=RECEIPT_SHA,
                inputs=inp.SHA, ordered_source=inp.REV, group_source=inp.GROUPS, seed=42, epoch=191,
                train_only=True, partitions=['train'], class_order=LABELS, class_counts=inp.COUNT,
                splits=locked['splits'], cohort=inp.COHORT, split=inp.SPLIT, manifest=inp.MANIFEST,
                column_sha256=COLUMN_SHA, raw=[1,2,4,5], optional=[30,34,38,42,77,78,79,80,81],
                modes=list(stats.MODES), batch=BATCH, threshold=probe.EPS, deletion_tolerance=probe.TOL,
                torch=str(torch.__version__), pyg=str(torch_geometric.__version__), numpy=str(np.__version__),
                device='cpu', threads=1, **ZERO)


def previous(repo):
    folder = 'correspondence_value_v1'
    names = ['config.json','audit.json','report.md']
    old = snapshot(repo, 'origin', FIRST, folder, names)
    new = snapshot(repo, 'origin', REF, folder, names+[RECEIPT])
    seal, y, cfg = new.json(RECEIPT), old.json('audit.json'), old.json('config.json')
    check(sha(new.data(RECEIPT)) == RECEIPT_SHA and seal['passed'] and seal['recomputed']
          and seal['result_commit'] == FIRST and seal['passes'] == 2 and y['passed']
          and y['prior_verified'] and cfg['train_only'] and cfg['class_order'] == LABELS
          and all(v['source_commit'] == BASE and v['protocol'] == Y_LOCK for v in (seal,y,cfg))
          and seal['train_graphs_per_pass'] == y['train_graph_reads'] == cache()['train_rows']
          and y['metadata_sha256'] == cache()['metadata_sha256']
          and y['flow_sha256'] == cache()['flow_sha256_expected'] and y['group_overlap'] == 0
          and all(v[k] == value for v in (seal,y) for k,value in ZERO.items() if k != 'formal_training')
          and all(old.data(k) == new.data(k) and sha(old.data(k)) == seal['sha256'][k] for k in names)
          and y['files'] == {k:v for k,v in seal['sha256'].items() if k != 'audit.json'}, 'Prior Y receipts')


def backbone(data):
    check(sha(data) == inp.SHA['base_C.pt'], 'Frozen base digest')
    state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)['model_state']
    seed = OperatorClassifier('GAT', seed=42)
    base = JointCrossLayerQueryClassifier(seed.flow_encoder, seed.packet_encoder, seed.fusion, 'flow')
    base.load_state_dict(state, strict=True)
    return base.requires_grad_(False).eval()


def sources(repo):
    previous(repo)
    rows, frozen, _, heads, _ = inp.load(repo)
    n = frozen['lengths'].long()
    meta = frozen['transitions'][:, 64:71].contiguous()
    check(sha(meta.numpy().tobytes()) == cache()['metadata_sha256'], 'Training step metadata')
    base = snapshot(repo, 'origin', inp.REV, 'conditional_complement_v1/source_checkpoints/seed42',
                    ['base_C.pt'])
    return rows, n, meta, backbone(base.data('base_C.pt')), heads['pair_true']


def partitions(rows):
    folds = torch.tensor([fold(g) for _,g,_ in rows])
    groups = set()
    for name, where in [('A', folds < 3), ('B', folds == 3), ('C', folds == 4)]:
        part = [rows[i] for i in torch.where(where)[0].tolist()]
        new = {k for _,k,_ in part}
        expected = cache()['splits'][name]
        check(len(part) == expected['n'] and len(new) == expected['groups'] and not groups & new
              and sha('|'.join(i for i,_,_ in part).encode()) == expected['ids_sha'], 'Train split '+name)
        groups.update(new)
    return folds


def metadata(rows, n, folds, flow, content):
    """Only equality ranks and counts leave the process. Never export packet digests."""
    observed = content.keys(flow, n, folds)
    novelty = content.novelty(folds)
    ranks = defaultdict(dict)
    def code(k, value):
        return ranks[k].setdefault(value, len(ranks[k]))
    fields = defaultdict(list)
    clean = flow[:, list(COLUMNS['clean'])].numpy().copy()
    clean[clean == 0] = 0
    raw = flow[:, [1,2,4,5]].reshape(-1, 2, 2).long()
    # Reuse the same field checks and unavailable masks as the model.
    from types import SimpleNamespace
    p, valid, rates, _ = extras(SimpleNamespace(flow=flow, raw=raw))
    flags = torch.cat((valid[:, :, None].float(), rates), 2)
    flags *= (raw.flip(1)[:, :, :1] > 0).float()
    cursor = 0
    for i, ((_, group, label), w, f) in enumerate(zip(rows, n.tolist(), folds.tolist())):
        layout = content.layout[i, :w+1]
        filled = int(layout[:, 4].sum())
        strict = novel = False
        if f == 4:
            seen, shared = observed[cursor]['seen'], novelty[cursor]
            strict = bool(filled and not (any(seen) or shared['shared_prefix'] or shared['shared_hist']))
            novel = strict and not shared['template_seen']
            cursor += 1
        layout_key = code('layout', layout.tobytes())
        values = (max(0, f-2), label, code('group', group), w+1, filled, int(content.present[i].sum()),
                  layout_key, code('clean', clean[i].tobytes()), code('hist', content.hist[i].tobytes()),
                  code('packet', (layout_key, content.sequences[i])), code('proto', tuple(p[i].tolist())),
                  code('flags', tuple(flags[i].flatten().tolist())), int(strict), int(novel))
        for name, value in zip(stats.META, values):
            fields[name].append(value)
    check(cursor == len(novelty) == len(observed), 'C coverage')
    return fields


def write_atomic(file, data):
    file.parent.mkdir(exist_ok=True, parents=True)
    temp = file.with_suffix(file.suffix+'.new')
    temp.write_bytes(data)
    os.replace(temp, file)


def block_result(folder, key, start, batch, base, head, net):
    """Cache only anonymous response counts. The training graph fingerprints are always rechecked."""
    target = folder/f'{start:06d}.json'
    token = sha(dump([key, start, list(batch.sample_id)]))
    if target.is_file():
        try:
            saved = json.loads(target.read_bytes())
            if saved['token'] == token and sha(dump(saved['value'])) == saved['sha256']:
                return saved['value']
        except (ValueError, KeyError, TypeError):
            print('Discarding invalid local count checkpoint at', start, flush=True)
    data, peaks = inspect_batch(base, head, net, batch)
    value = [data, peaks]
    write_atomic(target, dump(dict(token=token, value=value, sha256=sha(dump(value)))))
    return value


def synthetic(base, head, net):
    toy = probe.synthetic_batch()
    gradients = probe.gradients(base, head, toy)
    data, largest = inspect_batch(base, head, net, toy)
    return dict(synthetic=gradients, deletion630=probe.deletion630(net),
                synthetic_maxima=largest, synthetic_counts={k:sum(v) for k,v in data.items()})


def scan(repo, rev, scratch, timing):
    rows, n, meta, base, head = sources(repo)
    folds = partitions(rows)
    graphs = inp.TrainingGraphs(repo, rows)
    content = Blocks(len(rows))
    net = DirectionalLOO(False).eval()
    before = probe.fingerprint(base, head)
    key = sha(dump([configuration(rev), before]))
    mechanics = synthetic(base, head, net)
    data, degree, peaks, flows = defaultdict(list), {}, {}, []
    edge = 0
    for start in range(0, len(rows), BATCH):
        group = graphs.rows[start:start+BATCH]
        items = [graphs.load(r) for r in group]
        for graph in items:
            box = graph[probe.FP]
            content.add(graph['packet'].x.numpy(), box.edge_index.numpy(), box.edge_attr.numpy())
        batch = Batch.from_data_list(items)
        check(list(batch.sample_id) == [r['sample_id'] for r in group], 'Training graph order')
        lengths = n[start:start+len(group)]
        end = edge + int(lengths.sum())
        flow, complete = history.batch_inputs(batch, lengths, meta[edge:end])
        check(complete.all(), 'Broken chronological chain')
        flows.append(flow)
        for k, val in history.relation_support(batch).items():
            degree[k] = degree.get(k, 0)+val
        edge = end
        if 'real' not in mechanics and (lengths >= 2).any():
            mechanics['real'] = probe.gradients(base, head, batch)
            mechanics['real_batch'] = dict(start=start, graphs=len(group))
            if timing is not None:
                write_atomic(timing, dump(probe.benchmark(base, head, batch)))
        block, high = block_result(scratch, key, start, batch, base, head, net)
        for k,v in block.items():
            data[k].extend(v)
        for k,v in high.items():
            peaks[k] = max(peaks.get(k, 0.), v)
        if start % 4096 == 0 or graphs.reads == len(rows):
            print('Checked training graphs', graphs.reads, '/', len(rows), flush=True)
    flow = torch.cat(flows)
    topology = {k:v.tolist() for k,v in degree.items()}
    check(sha(flow.numpy().tobytes()) == cache()['flow_sha256_expected'] and topology == TOPOLOGY
          and graphs.reads == len(rows) == 107621 and edge == len(meta) == 1063099
          and before == probe.fingerprint(base, head) and content.count['empty'] == 568466
          and content.count['packets'] == 1170720 and not content.count['outside_nonzero']
          and content.count['truncated'] == 16528 and content.count['positive_all_zero'] == 1761, 'Full scan drift')
    data.update(metadata(rows, n, folds, flow, content))
    mechanics.update(maxima=peaks, topology=topology, payload=dict(content.count), frozen_equal=True,
                      integer_exact=True, adjacent_two_equal=True, packet_rebuild_equal=True,
                      one_direction_equal=True, inclusive_reparameterization_equal=True,
                      fixed_global_controls_equal=True, linear_mac_per_packet=2256)
    return stats.pack(data), mechanics


def build(rev, evidence, mechanics):
    table = stats.unpack(evidence)
    summary = stats.summarize(table, mechanics)
    files = {'config.json':dump(configuration(rev)), EVIDENCE:evidence, 'mechanics.json':dump(mechanics),
             'summary.json':dump(summary), 'report.md':stats.report(summary, mechanics).encode()}
    audit = dict(source_commit=rev, protocol=LOCK, prior_results=REF, prior_receipt_sha256=RECEIPT_SHA,
                 prior_verified=True, passed=True, train_graph_reads=107621, train_packets=1170720,
                 train_edges=1063099, group_overlap=0, train_groups=107575,
                 verified_additive_flows=107621, checked_receivers=1170720,
                 flow_sha256=cache()['flow_sha256_expected'], metadata_sha256=cache()['metadata_sha256'],
                 files={k:sha(v) for k,v in files.items()}, **ZERO)
    files['audit.json'] = dump(audit)
    return files


def compute(repo, rev, destination, scratch, measure=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = scan(repo, rev, scratch, destination/TIMING if measure else None)
    for name, value in build(rev, *result).items():
        write_atomic(destination/name, value)


if __name__ == '__main__':
    root, commit, dest, temp, number = sys.argv[1:]
    compute(Path(root), commit, Path(dest), Path(temp), number == '1')
