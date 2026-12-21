"""Fixed, train-internal S probes. Raw prefixes and equality digests never leave the scan."""
from collections import Counter
import hashlib

import numpy as np
import torch
from torch.nn.functional import one_hot

from . import flow_structure as s
from .flow_context_source import fixed_readout, shape_rotation

require = s.require
COLUMNS = {'clean': (*s.REDUCED, 46, *range(77, 82)), 'full': tuple(range(82))}
ARMS = ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'swap')
TRAINED = ('S0', 'S1', 'S2', 'S4', 'S5', 'S6')
TOL = 1e-9
KEYS = ('flow', 'layout', 'joint', 'full_joint', 'content')


class PacketBlocks:
    """Keep only layout, directional composition and transient duplicate indicators."""
    def __init__(self, size):
        self.layout = np.zeros((size, 20, 5), dtype=np.int64)
        self.hist = np.zeros((size, 2, 16), dtype=np.float64)
        self.present = np.zeros((size, 2), dtype=bool)
        self.prefixes = []
        self.sequences = []
        self.count = Counter({k: 0 for k in ('packets', 'empty', 'valid', 'truncated',
                                              'positive_all_zero', 'outside_nonzero')})

    def add(self, values, ends, attrs):
        i, m = len(self.prefixes), len(values)
        require(i < len(self.hist) and 1 <= m <= 20 and values.shape == (m, 1500)
                and attrs.shape == (m, 4) and ends.shape == (2, m)
                and (ends[0] == 0).all() and np.array_equal(np.sort(ends[1]), np.arange(m)),
                'Content shape or ownership')
        a = attrs[np.argsort(ends[1])]
        require(np.isfinite(a).all() and (a >= 0).all() and (a == np.floor(a)).all()
                and (a[:, 0] <= 1).all(), 'Invalid layout fields')
        require(np.isfinite(values).all() and values.min() >= 0 and values.max() <= 255
                and (values == np.floor(values)).all(), 'Invalid packet byte')
        self.layout[i, :m, :4] = a
        self.layout[i, :m, 4] = a[:, 3] > 0
        self.count['packets'] += m
        h = hashlib.sha256()
        packet_keys = []
        num = [0, 0]
        for x, (d, _, _, declared) in zip(values.astype(np.uint8), self.layout[i, :m, :4]):
            k = min(1500, int(declared))
            if x[k:].any():
                self.count['outside_nonzero'] += 1
                raise ValueError('Nonzero values outside declared prefix at training row '+str(i))
            if k == 0:
                self.count['empty'] += 1
                continue
            prefix = x[:k]
            self.count['valid'] += 1
            self.count['truncated'] += int(declared > k)
            self.count['positive_all_zero'] += int(not prefix.any())
            self.hist[i, d] += np.bincount(prefix >> 4, minlength=16)/k
            num[d] += 1
            key = hashlib.sha256(prefix.tobytes()).digest()
            packet_keys.append(key)
            h.update(bytes([int(d)])+k.to_bytes(2, 'big')+key)
        for d, total in enumerate(num):
            if total:
                self.hist[i, d] /= total
                self.present[i, d] = True
        self.prefixes.append(tuple(packet_keys))
        self.sequences.append(h.digest() if packet_keys else None)

    def tensors(self, n):
        require(len(self.prefixes) == len(n) == len(self.hist)
                and self.count['packets'] == int(n.sum())+len(n)
                and np.allclose(self.hist.sum(2), self.present, rtol=0, atol=1e-12), 'Incomplete Packet scan')
        layout = torch.from_numpy(self.layout).double()
        layout[:, :, 1:4] = layout[:, :, 1:4].log1p()
        mask = torch.from_numpy(self.present)
        return torch.cat((layout.flatten(1), mask.double()), 1), torch.from_numpy(self.hist), mask

    def keys(self, flow, n, folds):
        """Intern exact C equivalence classes and mark matches to A/B without using labels."""
        coded, classes = [], {k: {} for k in KEYS}
        sets = [[set() for _ in range(3)] for _ in range(2)]
        def row(i):
            return (self.sequences[i], self.prefixes[i], self.hist[i].tobytes())
        for j, mask in enumerate((folds < 3, folds == 3)):
            seq, packet, hist = sets[j]
            for i in torch.where(mask)[0].tolist():
                h, keys, p = row(i)
                if keys:
                    seq.add(h)
                    packet.update(keys)
                    hist.add(p)
        raw = flow.detach().numpy().copy()
        raw[raw == 0] = 0
        clean = raw[:, list(COLUMNS['clean'])]
        for i in torch.where(folds == 4)[0].tolist():
            h, keys, p = row(i)
            l = self.layout[i, :int(n[i])+1].tobytes()
            f = clean[i].tobytes()
            parts = [f, l, (f, l), (raw[i].tobytes(), l), p]
            codes = {k: classes[k].setdefault(v, len(classes[k])) for k, v in zip(KEYS, parts)}
            flags = [0, 0, 0]
            if keys:
                for bit, (seq, packet, hist) in enumerate(sets):
                    tests = (h in seq, any(x in packet for x in keys), p in hist)
                    flags = [z | (int(test) << bit) for z, test in zip(flags, tests)]
            coded.append(dict(keys=codes, seen=flags, present=self.present[i].tolist()))
        return coded


def rotate(records):
    """C-only exchange. Unassignable equivalence classes stay absent as a whole."""
    return shape_rotation([x['sample_id'] for x in records], [x['group_id'] for x in records],
                          [x['keys']['joint'] if x['windows'] else None for x in records])


def reference(f, hist, present, n, folds, lengths):
    """Estimate directional means on A with nonempty payloads. Never fit a zero placeholder."""
    p, u = torch.zeros_like(hist), torch.zeros_like(hist)
    stats = {}
    for k in lengths:
        rows = torch.where(n == k)[0]
        require(all((folds[rows] == part).any() for part in (3, 4)), 'Absent B or C length')
        stats[str(k)] = []
        for d in range(2):
            seen = present[rows, d]
            ref = (folds[rows] < 3) & seen
            held = (folds[rows] == 4) & seen
            rec = dict(A=int(ref.sum()), B=int(((folds[rows] == 3) & seen).sum()),
                       C=int(held.sum()), active=bool(ref.sum() >= 2), mse=None, mean_mse=None)
            if rec['active']:
                values = hist[rows, d]
                prediction, avg = s.predict_behavior(f[rows], values, ref)
                p[rows[seen], d] = values[seen]-avg
                u[rows, d] = prediction-avg
                if held.any():
                    rec['mse'] = float((values[held]-prediction[held]).square().mean())
                    rec['mean_mse'] = float((values[held]-avg).square().mean())
            stats[str(k)].append(rec)
    return p.flatten(1), u.flatten(1), stats


def terms(p, u, donor_u):
    base = p.square()+u.square()
    aligned = (p-u).square()
    wrong = base-2*p*donor_u
    require(torch.allclose(aligned, base-2*p*u, atol=TOL, rtol=0), 'Bad quadratic identity')
    return base, aligned, wrong


def probe(flow, blocks, n, folds, lengths, mode, labels_b, mapping, exchange):
    """Only the requested B labels are accepted. S3 and swap never refit B coefficients."""
    layout, hist, present = blocks
    use = (n == 1) if lengths == (1,) else (n >= 2)
    idx = torch.where(use & (folds >= 3))[0]
    train = folds[idx] == 3
    held = idx[~train]
    require(labels_b.dtype == torch.long and labels_b.shape == (int(train.sum()),), 'B labels only')
    y = one_hot(labels_b, 8).double()
    peer = mapping[idx]
    require((peer >= 0).all() and torch.equal(n[peer], n[idx]) and torch.equal(folds[peer], folds[idx])
            and (peer != idx).all() and torch.equal(peer.sort().values, idx), 'Invalid S6 pairing')
    f = flow[:, list(COLUMNS[mode])].double()
    f = f.sign()*f.abs().log1p()
    p, u, estimates = reference(f, hist, present, n, folds, lengths)
    base, own, wrong = terms(p[idx], u[idx], u[peer])
    x0 = torch.cat((one_hot(n[idx], 20).double(), f[idx]), 1)
    x1 = torch.cat((x0, layout[idx]), 1)
    actual = hist[idx].flatten(1)
    x2 = torch.cat((x1, actual), 1)
    public = torch.cat((x2, u[idx]), 1)
    designs, predictions = {}, {}
    inputs = (x0, x1, x2, *(torch.cat((public, a), 1) for a in (base, own, wrong)))
    for arm, features in zip(TRAINED, inputs):
        predictions[arm], designs[arm] = s.readout(features, train, y)
    use_swap = exchange[held] >= 0
    src, dst = held[use_swap], exchange[held[use_swap]]
    require(torch.equal(src, dst.sort().values) and (src != dst).all()
            and torch.equal(n[src], n[dst]) and torch.equal(layout[src], layout[dst])
            and torch.equal(flow[src][:, list(COLUMNS['clean'])], flow[dst][:, list(COLUMNS['clean'])]),
            'Wrong C content pairing')
    other = actual.clone()
    other[~train] = hist[torch.where(use_swap, exchange[held], held)].flatten(1)
    s2, predictions['S3'] = fixed_readout(x1, (actual, other), train, y)
    s5, predictions['swap'] = fixed_readout(public, (own, wrong), train, y)
    for name, replay in [('S2', s2), ('S5', s5)]:
        require(torch.allclose(replay, predictions[name], atol=TOL, rtol=0)
                and torch.equal(replay.argmax(1), predictions[name].argmax(1)), 'Coefficients drift '+name)
    absent = ~present[held].any(1)
    require((own[~train][absent] == wrong[~train][absent]).all()
            and torch.equal(s5[absent], predictions['swap'][absent]), 'Empty-payload response')
    output = torch.stack([predictions[k] for k in ARMS], 1)
    require(torch.isfinite(output).all(), 'Nonfinite readout')
    # Skip missing S3 rows in both the export and every S3 comparison.
    changed = ((actual-other)[~train].abs().amax(1) > TOL) & use_swap
    varied = (own-wrong)[~train].abs().amax(1) > TOL
    gap = (u[held]-u[mapping[held]]).abs().amax(1) > TOL
    codes = {}
    # Ignore predicted directions that cannot contribute to the cross term.
    observed_u = u[held]*present[held].repeat_interleave(16, dim=1)
    uid = [codes.setdefault(v.tobytes(), len(codes)) for v in (observed_u+0.).numpy()]
    return held, output, list(zip(changed.tolist(), varied.tolist(), gap.tolist(), uid)), dict(
        B=int(train.sum()), C=len(held), designs=designs, estimates=estimates,
        fixed_weight_checked=['S2', 'S5'], no_content_checked=int(absent.sum()))
