"""Allowlisted train-only sources and isolated first-layer projections."""
from collections import defaultdict
import hashlib
import heapq
import io
import json
import re

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from dpti_replay import REV, SPLIT, check, snapshot, restore_models
from fixed_transition_archive import canonical_sha
from flow_transition_preflight import layout
from grouped_graphs import FrozenGraphs
from run_packet_transition_readout import chronological_edges

LOCK = 'e71bfd6de0723dcd20e4875da223e2a1d41042d6'
GROUPS = '47dcb43ddc8e2532d1c26b07766722667ffdc2fd'
SHA = {
    'frozen_train_features.pt': 'd40688d067cb77ab4f1d96f8cfc58e99f5bf41b45cb72733bb08e7932bb7fd3d',
    'pair_true/best.pt': '80a07ff28aff1c27e3a698b6832fa3a1b07deeead913f4b02520e9ed3393d55d',
    'base_C.pt': '3070acd40203ee3a3944dc5805452eb3a2d73218aa24b31379bdfd5cbb523568',
    'train_oof.jsonl.gz': '29acdcb35dd8d31756d601a9e2e64c3f516feb54cf5db23b8875459e0e5c6cab',
}
MANIFEST = 'b8e9b0810471d0c2b52033488fab640625c3731315afd5d2add1571bd2518827'
COHORT = 'ff1a3154aefffe0987c4eb4ad325af34710d96b9e0a762609f2298fc0ce06755'
FROZEN = 'c29a6433880f6e5ad8a45d387abef07cf54f895277f9f89b313edecfa7feedc6'
COUNT = [19112, 4359, 13914, 18224, 19200, 11802, 19140, 1870]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(repo):
    def read(rev, folder, *names):
        view = snapshot(repo, 'origin', rev, folder, names)
        for name in names:
            check(view.verified[name]['sha256'] == SHA[name], 'Input changed ' + name)
        return view

    src = read(REV, 'transition_pair_shuffle_s42_v1', 'frozen_train_features.pt', 'pair_true/best.pt')
    train, saved = src.tensor('frozen_train_features.pt'), src.tensor('pair_true/best.pt')
    source = train['binding']['source']
    check(saved['binding']['source'] == source and source['backbone_seed'] == 42
          and source['frozen_c_sha256'] == FROZEN and source['split_id'] == SPLIT
          and source['manifest_sha256'] == MANIFEST
          and saved['binding']['frozen_cache_sha256']['train'] == SHA['frozen_train_features.pt'],
          'Seed, cache, backbone or split mismatch')
    models, digests = restore_models({'pair_true': saved}, {'checkpoint_epochs': {'pair_true': 191}}, 'cpu')
    ids, y = train['ids'], [int(x) for x in train['labels']]
    check(len(ids) == len(set(ids)) == len(y) == 107621 and canonical_sha(list(zip(ids, y))) == COHORT
          and torch.bincount(torch.tensor(y)).tolist() == COUNT, 'Training cohort changed')
    view = read(GROUPS, 'flow_hard_packet_v1_preflight', 'train_oof.jsonl.gz')
    rows = [(r['sample_id'], r['group_id'], r['label']) for r in view.rows('train_oof.jsonl.gz')]
    check([(sid, label) for sid, _, label in rows] == list(zip(ids, y)) and
          len({g for _, g, _ in rows}) == 107575, 'Group archive order or IDs')
    f = train['features']
    n, x = f['lengths'], f['transitions']
    check(n.shape == (len(ids),) and int(n.max()) <= 19 and int(n.sum()) == 1063099,
          'Window lengths')
    layout(x, n)
    for k in ('flow', 'packet', 'packet_mean'):
        check(f[k].shape == (len(ids), 64) and torch.isfinite(f[k]).all(), 'Invalid ' + k)
    base = read(REV, 'conditional_complement_v1/source_checkpoints/seed42', 'base_C.pt')
    blob = base.data('base_C.pt')
    # The historical checkpoint includes numpy RNG objects. Never deserialize an unpinned file.
    check(sha(blob) == SHA['base_C.pt'] == train['binding']['input_sha256'][
        'outputs/joint_cross_layer_query_s42_v1/C/best.pt'], 'Base C binding')
    state = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=False)['model_state']
    wf = state['flow_encoder.convs1.convs.<flow___contain___packet>.lin_src.weight']
    wp = state['packet_encoder.convs1.convs.<packet___link___packet>.lin_src.weight']
    check(wf.shape == (64, 82) and wp.shape == (64, 1500) and
          all(torch.isfinite(w).all() and not w.requires_grad for w in (wf, wp)), 'First-layer weights')
    return rows, f, (wf, wp), models, digests


class TrainingGraphs(FrozenGraphs):
    """Reuse verified graph fingerprint checks. Only decode the train rows of the pinned index."""
    def __init__(self, repo, rows):
        self.root = (repo/'data/processed/CICIoT2023_processed/processed').resolve()
        manifest = repo/'data/processed/ciciot2023_grouped_input_v1/samples.jsonl'
        payload = manifest.read_bytes()
        check(sha(payload) == MANIFEST, 'Frozen sample index mismatch')
        self.rows = [json.loads(line) for line in payload.splitlines() if b'"partition": "train"' in line]
        check([(r['sample_id'], r['group_id'], r['label']) for r in self.rows] == rows, 'Graph ID alignment')
        paths = [r['path'] for r in self.rows]
        # Legacy filenames predate the group split. The pinned train IDs are authoritative.
        check(len(set(paths)) == len(rows) and all(re.fullmatch(r'data_(?:test_)?[0-9]+\.pt', p) for p in paths),
              'Unexpected shared shard or path')
        check(all(r['partition'] == 'train' and r['container_offset'] == 0
                  and r['sample_id'] == 'edge_sha256:' + r['edge_hash']
                  and r['group_id'] == 'node_sha256:' + r['node_hash'] for r in self.rows),
              'Invalid training graph index')
        self.reads = 0

    def load(self, row):
        check(row['partition'] == 'train', 'Only training graphs allowed')
        g = super().load(row)
        self.reads += 1
        return g


def isolated(flow, packet, src, dst, weights):
    wf, wp = weights
    # Subtract before projecting to avoid cancellation induced by two rounded matrix products.
    return F.linear(flow.float(), wf), F.linear(packet[dst].float() - packet[src].float(), wp)


@torch.no_grad()
def extract(graphs, frozen, weights):
    flow, packet, off = [], [], 0
    for start in range(0, len(graphs.rows), 128):
        part = graphs.rows[start:start+128]
        batch = Batch.from_data_list([graphs.load(r) for r in part])
        check(list(batch.sample_id) == [r['sample_id'] for r in part], 'Batched graph order')
        src, dst, meta, lengths, count = chronological_edges(batch)
        n = frozen['lengths'][start:start+len(part)]
        original = frozen['transitions'][off:off+len(src)]
        check(torch.equal(n, torch.as_tensor(lengths)) and not count['cross_flow_links']
              and torch.equal(original[:, 64:70], torch.from_numpy(meta)), 'Chronological edge drift')
        links = (dst[:-1] == src[1:]) & (batch['packet'].batch[src[:-1]].numpy() ==
                                          batch['packet'].batch[src[1:]].numpy())
        check(torch.equal(original[:-1, 70].bool(), torch.from_numpy(links)), 'Window continuity')
        inputs = batch['flow'].x, batch['packet'].x
        f, p = isolated(*inputs, src, dst, weights)
        if start == 0:
            check(torch.equal(f, isolated(inputs[0], inputs[1]*0, src, dst, weights)[0])
                  and torch.equal(p, isolated(inputs[0]*0, inputs[1], src, dst, weights)[1]),
                  'Cross-path dependency in isolated projection')
        flow.append(f)
        packet.append(p)
        off += len(src)
        if start % 8192 == 0 or graphs.reads == len(graphs.rows):
            print('Projected training graphs', graphs.reads, '/', len(graphs.rows), flush=True)
    check(graphs.reads == len(graphs.rows) and off == len(frozen['transitions']), 'Training reads')
    return torch.cat(flow), torch.cat(packet)


def standardize(x):
    check(torch.isfinite(x).all(), 'Nonfinite projected data')
    scale, mu = torch.std_mean(x, dim=0, unbiased=False)
    std = torch.where(scale < 1e-8, torch.ones_like(scale), scale)
    z = ((x-mu)/std).clamp(-8, 8)
    check(torch.isfinite(z).all() and torch.isfinite(std).all(), 'Normalization failure')
    return z, {'stats_sha256': sha(torch.stack((mu, std)).numpy().tobytes()),
               'constant_columns': int((scale < 1e-8).sum())}


def windows_at(x, n, offsets, idx):
    lengths = n[idx]
    starts = offsets[idx] - (lengths.cumsum(0) - lengths)
    return x[torch.arange(int(lengths.sum())) + torch.repeat_interleave(starts, lengths)]


def match(rows, hist):
    buckets = defaultdict(lambda: defaultdict(list))
    for i, ((sid, gid, y), counts) in enumerate(zip(rows, hist)):
        if sum(counts):
            buckets[y, tuple(counts)][gid].append(i)
    pairs = []
    for _, groups in sorted(buckets.items()):
        for items in groups.values():
            items.sort(key=lambda i: sha(('42|' + rows[i][0]).encode()))
        heap = [(-len(items), gid) for gid, items in groups.items()]
        heapq.heapify(heap)
        while len(heap) > 1:
            a, x = heapq.heappop(heap)
            b, z = heapq.heappop(heap)
            pairs.append((groups[x].pop(), groups[z].pop()))
            for size, group in ((a, x), (b, z)):
                if size < -1:
                    heapq.heappush(heap, (size+1, group))
    return pairs


def validate_pairs(rows, hist, pairs):
    used = set()
    for i, j in pairs:
        check(i != j and i not in used and j not in used and rows[i][1] != rows[j][1]
              and rows[i][2] == rows[j][2] and sum(hist[i]) > 0 and hist[i] == hist[j],
              'Duplicate, same group, class or direction mismatch')
        used.update((i, j))
    check(len(used) == 2*len(pairs), 'Unbalanced endpoints')


def identical(x, n):
    """Exact equality of ordered windows within equal-length pairs. Both halves packed in x."""
    a, b = x.chunk(2)
    return torch.segment_reduce((a != b).any(1).float(), 'sum', lengths=n) == 0


def pair_plan(rows, f):
    x, n = f['transitions'], f['lengths']
    hist = torch.segment_reduce(x[:, 64:68], 'sum', lengths=n).int().tolist()
    pairs = match(rows, hist)
    validate_pairs(rows, hist, pairs)
    check(len(pairs) == 45717, 'Raw pairing drift')
    ij = torch.tensor(pairs)
    same = []
    for block in ij.split(512):
        i, j = block.T
        edges = windows_at(x, n, f['offsets'], torch.cat((i, j)))
        eq = identical(edges[:, :70], n[i])
        same.extend((eq | (f['flow'][i] == f['flow'][j]).all(1)).tolist())
    check(len(pairs) - sum(same) == 42963, 'Historical pairing check')
    return ij, hist, same


def orientations(records):
    groups = defaultdict(list)
    for r in records:
        if r['kept']:
            groups[r['label'], r['windows'] > 1].append(r)
    for entries in groups.values():
        entries.sort(key=lambda r: sha(('sign|'+r['left']+'|'+r['right']).encode()))
        for k, r in enumerate(entries):
            r['sign'] = 1 - 2*(k % 2)
