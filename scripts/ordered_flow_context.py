"""E0--E5: frozen validation only. Reconstruct H2 from a complete chain plus its mean."""
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

import dpti_replay as old
from dpti_replay import check, dump, snapshot
from run_transition_pair_cross_replay import raw
from xgnid.flow_query_pooling import QueryPacketPool
from ordered_flow_context_stats import ARMS, summarize, report

OUT = 'ordered_flow_context_replay_v1'
LOCK = '322bdb8a52e4f659dabaa894d2572077d2cdbf17'
ARCHIVE = '6365bc7476bb20fec36bb76f924a56d5e8e4b1d7'
FILES = ['report.md', 'summary.json', 'validation.jsonl.gz', 'audit.json']
C = 'joint_cross_layer_query_s42_v1/C/best.pt'
COVER = 'packet_temporal_specialization_v1/coverage/val.jsonl.gz'
BINDING = 'packet_temporal_specialization_v1/coverage/val_receipt.json'
D4 = 'dpti_replay_v1_4bx5a8o9/validation.jsonl.gz'
D_AUDIT = 'dpti_replay_v1_4bx5a8o9/publication/github_audit.json'
B0 = 'dpti_screen_v1/selected.jsonl.gz'
NODES = 'representation_diagnosis_v1/representations.pt'
HASH = {
    C: '3070acd40203ee3a3944dc5805452eb3a2d73218aa24b31379bdfd5cbb523568',
    COVER: 'e496dbd42af660d8c5c1cfc734f9de767740440cd36bbc8d305e41982485b4d1',
    BINDING: '7f41d8991e403d9283ea167539301191c9586b397e843ac79a7409d9b113b39b',
    D4: 'e77fae7c471ac05a0b729e5427bf793b1ff28df6145ca35b79a2859deeab84a2',
    D_AUDIT: '4a33d1af97fbf84a3f73f7e6c9625c6306675627a1e8c7101a7db363d3097fdb',
    B0: 'ab56e27b0d1b6ee19d863186515d28f7ea29441d920fac95239769bf694adbc2',
    NODES: 'a4c8420bf8e18ca70bbe590fe803ed17d51546cfac05fef6e6f2827d54b696bb',
}
ATOL, RTOL = 2e-4, 2e-5


def load(repo):
    cache, models, digests, _ = old.inputs(repo)
    views = {}
    for path, expected in HASH.items():
        folder, name = path.split('/', 1)
        ref = old.REV if path == C else ARCHIVE
        view = snapshot(repo, 'origin', ref, folder, [name])
        check(view.verified[name]['sha256'] == expected, 'Wrong digest ' + path)
        views[path] = view, name
    def data(path):
        view, name = views[path]
        return view.data(name)
    def records(path):
        return [json.loads(b) for b in gzip.decompress(data(path)).splitlines()]
    receipt = json.loads(data(D_AUDIT))
    check(receipt['passed'] and receipt['recomputed'] and receipt['test_reads'] == 0
          and receipt['sha256']['validation.jsonl.gz'] == HASH[D4], 'D4 receipt')
    binding = json.loads(data(BINDING))
    source = cache['binding']['source']
    check(binding['binding']['source']['source'] == source and binding['sha256'] == HASH[COVER],
          'Coverage lineage')
    # Only this SHA-locked legacy checkpoint has a NumPy RNG object.
    saved = torch.load(io.BytesIO(data(C)), map_location='cpu', weights_only=False)
    state = saved['model_state']
    cfg = saved['config']
    check(saved['epoch'] == 48 and cfg['arm'] == 'C' and cfg['query_source'] == 'flow'
          and cfg['protocol']['seed'] == 42 and list(cfg['labels']) == old.LABELS
          and raw.state_digest(state) == source['frozen_c_sha256'], 'Wrong query source')
    pool = QueryPacketPool('flow')
    pool.load_state_dict({k.split('.', 1)[1]: v for k, v in state.items() if k.startswith('packet_pool.')})
    models['pool'] = pool.requires_grad_(False).eval()
    digests['pool'] = raw.state_digest(pool.state_dict())
    # Whole projection retained to independently verify the difference path.
    cross = torch.nn.Linear(128, 64)
    cross.load_state_dict({k.split('.', 1)[1]: v for k, v in state.items() if k.startswith('cross_layer.')})
    models['cross'] = cross.requires_grad_(False).eval()
    digests['cross'] = raw.state_digest(cross.state_dict())
    view, name = views[NODES]
    subset = view.tensor(name)['queries']
    queries = {r['sample_id']: r for r in subset}
    check(len(queries) == len(subset) == 649 and queries.keys() <= set(cache['ids']), 'Node reference')
    return cache, models, digests, queries, records(COVER), records(D4), records(B0)


def mapping(ids, lengths, eligible):
    check(len(set(ids)) == len(ids) == len(lengths) == len(eligible), 'Invalid identities')
    groups = defaultdict(list)
    for i, key in enumerate(zip(lengths, eligible)):
        groups[key].append(i)
    targets = list(range(len(ids)))
    for group in groups.values():
        group.sort(key=lambda i: hashlib.sha256(('flow-context-v1|' + ids[i]).encode()).digest())
        for i, j in zip(group, group[1:] + group[:1]):
            check(i != j or len(group) == 1, 'Fixed point')
            targets[i] = j
    check(sorted(targets) == list(range(len(ids))), 'Donor reuse')
    return targets


def reconstruct(mean, edges):
    check(mean.shape == (64,) and edges.ndim == 2 and edges.shape[1] == 64, 'Bad node shape')
    rel = torch.cat((mean.new_zeros(1, 64), edges)).double().cumsum(0)
    return (rel - rel.mean(0) + mean.double()).to(mean.dtype)


def packet_delta(cross, base, native, changed):
    return base + F.linear(changed - native, cross.weight[:, 64:])


def close(errors, name, actual, expected):
    check(actual.shape == expected.shape, name + ' shape')
    err = float((actual - expected).abs().max())
    errors[name] = max(errors.get(name, 0.), err)
    check(torch.allclose(actual, expected, atol=ATOL, rtol=RTOL), name + ' max error ' + str(err))


def validate(cache, coverage, d4, selected):
    ids = cache['ids']
    y = cache['labels']
    f = cache['features']
    lengths = f['lengths'].tolist()
    check(len(coverage) == len(d4) == len(selected) == len(ids) == len(lengths) == 13446
          and sum(lengths) == len(f['transitions']) == 134039, 'Incomplete source')
    pairs = []
    for i, n in enumerate(lengths):
        c, a, b = coverage[i], d4[i], selected[i]
        check(all((r['sample_id'], r['label']) == (ids[i], int(y[i])) for r in (c, a, b)),
              'Misaligned validation')
        check(c['nodes'] == n+1 and c['valid_links'] == n and c['segment_lengths'] == [n+1],
              'Not a complete chain')
        check(a['swaps']['D4'] == b['pair'] and a['pred']['D0'] == b['pred']['B0']
              and len(set(b['pred'].values())) == 1 and (not b['active'] or b['pair']), 'Reference mismatch')
        pairs.append(bool(b['pair']))
    return lengths, mapping(ids, lengths, pairs)


def reference_check(models, ref, nodes, flow, other, q, altered, packet, errors):
    # Original intermediate tensors, never selected by intervention response.
    close(errors, 'H2', nodes, ref['h2.packet'])
    close(errors, 'flow', flow, ref['pool.flow'])
    close(errors, 'native_query', q, ref['query.packet'])
    close(errors, 'native_packet', packet, ref['cross.packet'])
    actual = ref['h2.packet']
    index = torch.zeros(len(actual), dtype=torch.long)
    donor = models['pool'](other, actual, index, 1)[0]
    for tag, second in [('off', actual.mean(0, keepdim=True)), ('mis', donor)]:
        direct = models['cross'](torch.cat((ref['h1.packet'].mean(0, keepdim=True), second), 1))
        close(errors, tag + '_direct', altered[tag], direct)


@torch.inference_mode()
def replay(cache, models, queries, coverage, d4, selected):
    lengths, donors = validate(cache, coverage, d4, selected)
    f, ids = cache['features'], cache['ids']
    model = models['pair_true']
    offsets = [0] + f['lengths'].cumsum(0).tolist()
    errors, rows = {}, []
    for start in range(0, len(ids), 16):
        stop = min(start+16, len(ids))
        span = slice(start, stop)
        flow, mean, base, size = [f[k][span] for k in ('flow', 'packet_mean', 'packet', 'lengths')]
        other = f['flow'][donors[span]]
        x = f['transitions'][offsets[start]:offsets[stop]]
        nodes, swaps = [], []
        for i in range(start, stop):
            seg = f['transitions'][offsets[i]:offsets[i+1]]
            m, plan = old.plan(ids[i], seg.numpy())
            pair = plan['swaps']['D4']
            check((list(pair) if pair else None) == selected[i]['pair'], 'D4 plan changed')
            swaps.extend(k + offsets[i] - offsets[start] for k in m['D4'])
            nodes.append(reconstruct(mean[i-start], seg[:, :64]))
        owner = torch.repeat_interleave(torch.arange(stop-start), size+1)
        all_nodes = torch.cat(nodes)
        native, att = models['pool'](flow, all_nodes, owner, stop-start)
        mismatch, alt = models['pool'](other, all_nodes, owner, stop-start)
        altered = {k: packet_delta(models['cross'], base, native, h)
                   for k, h in [('off', mean), ('mis', mismatch)]}
        real = model.readout(mean, x, size)[0]
        swapped = model.readout(mean, x, size, context_right=torch.tensor(swaps, dtype=torch.long))[0]
        scores = {name: model.fusion(flow, p + delta)[0] for name, p, delta in (
            ('E0', base, real), ('E1', altered['off'], real), ('E2', altered['mis'], real),
            ('E3', base, swapped), ('E4', altered['mis'], swapped), ('E4off', altered['off'], swapped))}
        check(all(t.shape == (stop-start, 8) and torch.isfinite(t).all() for t in scores.values()),
              'Invalid scores')
        for a, b in [('E0', 'D0'), ('E3', 'D4')]:
            close(errors, a, scores[a], torch.tensor([r['logp'][b] for r in d4[span]]))
            check(scores[a].argmax(1).tolist() == [r['pred'][b] for r in d4[span]], a + ' labels')
        close(errors, 'screen_B0', scores['E0'], torch.tensor([r['logp']['B0'] for r in selected[span]]))
        for k, i in enumerate(range(start, stop)):
            sid, y = ids[i], int(cache['labels'][i])
            if sid in queries:
                check(queries[sid]['label'] == y, 'Query label')
                reference_check(models, queries[sid]['features'], nodes[k], flow[k:k+1], other[k:k+1],
                                native[k:k+1], {t: v[k:k+1] for t, v in altered.items()}, base[k:k+1], errors)
            weights = att[owner == k]
            movement = float((weights - alt[owner == k]).abs().sum())
            row = dict(sample_id=sid, label=y, windows=lengths[i], donor_id=ids[donors[i]],
                       same_flow_vector=torch.equal(flow[k], other[k]), pair=selected[i]['pair'],
                       active=selected[i]['active'], attention_l1=movement,
                       query_shift_l2=float((native[k]-mismatch[k]).norm()),
                       uniform_l1=float((weights - 1/len(weights)).abs().sum()),
                       packet_shift_l2=float((base[k]-altered['mis'][k]).norm()),
                       transition_shift_l2=float((real[k]-swapped[k]).norm()),
                       pred={a: int(scores[a][k].argmax()) for a in ARMS},
                       logp={a: scores[a][k].tolist() for a in ARMS})
            rows.append(row)
        if stop % 3200 == 0 or stop == len(ids):
            print('Validation', stop, '/', len(ids), flush=True)
    return rows, errors


def compute(repo, rev):
    torch.set_num_threads(1)
    cache, models, digests, queries, *gold = load(repo)
    rows, errors = replay(cache, models, queries, *gold)
    old.verify_frozen(models, digests)
    stats = summarize(rows)
    packed = io.BytesIO()
    with gzip.GzipFile(fileobj=packed, mode='wb', mtime=0, compresslevel=5) as z:
        for r in rows:
            z.write((json.dumps(r, separators=(',', ':'), allow_nan=False)+'\n').encode())
    files = {'summary.json': dump(stats), 'report.md': report(stats).encode(),
             'validation.jsonl.gz': packed.getvalue()}
    audit = dict(passed=True, source_commit=rev, protocol=LOCK, ordered_source=old.REV,
                 reference_archive=ARCHIVE, ordered_inputs=old.HASHES, input_sha256=HASH,
                 frozen_states=digests, split=old.SPLIT, classes=old.LABELS,
                 seed=42, ordered_epoch=191, query_source_epoch=48, torch=str(torch.__version__),
                 validation_ids=len(rows), node_reference_ids=len(queries), atol=ATOL, rtol=RTOL,
                 max_abs_errors=errors, E0_D0_matches=len(rows), E3_D4_matches=len(rows),
                 model_updates=0, test_reads=0, formal_predictions_changed=0,
                 files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    files['audit.json'] = dump(audit)
    return files


if __name__ == '__main__':
    repo, rev, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    files = compute(repo, rev)
    out.mkdir(exist_ok=False)
    for name, data in files.items():
        (out/name).write_bytes(data)
    print(files['report.md'].decode())
