"""Train-internal T features. Packet bytes, hashes and vectors never enter an export."""
from collections import Counter, defaultdict
import hashlib

import numpy as np
import torch
from torch.nn.functional import one_hot

from . import packet_content as S

require = S.require
CONTEXT = (*range(30, 46), *range(77, 82))
ARMS = ('layout_payload', 'extra', 'additive', 'interaction')
EPS = 1e-9


class Blocks(S.PacketBlocks):
    def __init__(self, size):
        super().__init__(size)
        self.templates = []

    def add(self, values, ends, attrs):
        super().add(values, ends, attrs)
        i = len(self.templates)
        self.templates.append(tuple(
            hashlib.sha256((v[:min(int(a[3]), 16)].astype(np.uint8) >> 4).tobytes()).digest()
            for v, a in zip(values, self.layout[i]) if a[3] > 0))

    def novelty(self, folds):
        """Count distinct receiving flows, never multiple copies within a flow."""
        a = np.flatnonzero(folds.numpy() < 4)
        c = np.flatnonzero(folds.numpy() == 4)
        known = {t for i in a for t in self.templates[i]}
        prefixes = Counter(k for i in c for k in set(self.prefixes[i]))
        templates = Counter(k for i in c for k in set(self.templates[i]))
        hist = Counter(self.hist[i].tobytes() for i in c)
        return [dict(shared_prefix=any(prefixes[x] > 1 for x in self.prefixes[i]),
                     shared_hist=bool(self.prefixes[i]) and hist[self.hist[i].tobytes()] > 1,
                     template_seen=any(t in known or templates[t] > 1 for t in self.templates[i]))
                for i in c]


def center(layout_id, x, actual, folds):
    """Subtract A conditional means only. Mark unsupported exact layouts."""
    idx = torch.as_tensor(layout_id, dtype=torch.long)
    ref = folds < 3
    counts = torch.bincount(idx[ref], minlength=int(idx.max())+1)
    have = counts[idx] >= 2
    def residual(v):
        total = v.new_zeros((len(counts), v.shape[1]))
        total.index_add_(0, idx[ref], v[ref])
        return (v-total[idx]/counts[idx].clamp_min(1)[:, None])*have[:, None]
    return residual(x), residual(actual), counts[idx]


def expectation(n, r, p, present, support, folds):
    """One A-only within-layout regression per window count. No C observations in u."""
    u = torch.zeros_like(p)
    errors = {}
    mask = present.repeat_interleave(16, dim=1)
    for k in range(1, 20):
        eligible = (n == k) & (support >= 2) & present.any(1)
        a, c = eligible & (folds < 3), eligible & (folds == 4)
        if a.any():
            scale = r[a].square().mean(0).sqrt()
            scaled = r[eligible]/torch.where(scale < 1e-10, torch.ones_like(scale), scale)
            beta = S.s.b.ridge(scaled[folds[eligible] < 3], p[a])
            u[eligible] = (scaled @ beta)*mask[eligible]
        errors[str(k)] = dict(A=int(a.sum()), C=int(c.sum()),
                              directions=int(present[c].sum()),
                              base_sse=float(p[c].square().sum()),
                              context_sse=float((p[c]-u[c]).square().sum()))
    require(torch.isfinite(u).all() and not u[~mask].any(), 'Invalid context or missingness')
    return u, errors


def fit(x, b, target):
    """Expose only the last block's unstandardized slope for a fixed-coefficient swap."""
    require(x.dtype == torch.double and len(target) == int(b.sum()) and (~b).any(), 'B labels only')
    sd, mu = torch.std_mean(x[b], dim=0, unbiased=False)
    scale = torch.where(sd < 1e-10, torch.ones_like(sd), sd)
    xb = (x[b]-mu)/scale
    avg = target.mean(0)
    coef = S.s.b.ridge(xb, target-avg)
    score = avg + ((x[~b]-mu)/scale) @ coef
    sv = torch.linalg.svdvals(xb)
    require(torch.isfinite(score).all(), 'Bad T prediction')
    return score, coef/scale[:, None], dict(width=x.shape[1], rank=int((sv > sv[0]*S.s.RANK_TOL).sum()))


def contexts(flow, blocks, n, folds, labels_b, records):
    """Emit C scores and fixed-readout responses indexed only by within-layout X codes."""
    layout, hist, present = blocks.tensors(n)
    raw = flow[:, list(CONTEXT)].double()
    x = raw.sign()*raw.abs().log1p()
    actual = hist.flatten(1)
    layouts = {}
    codes = [layouts.setdefault(q.tobytes(), len(layouts)) for q in blocks.layout]
    r, p, support = center(codes, x, actual, folds)
    u, errors = expectation(n, r, p, present, support, folds)
    idx_c = torch.where(folds == 4)[0]
    require(len(idx_c) == len(records) and len(labels_b) == int((folds == 3).sum()), 'Wrong partitions')
    designs = {}
    for section, use in [('single', n == 1), ('multi', n >= 2)]:
        ix = torch.where(use & (folds >= 3))[0]
        b = folds[ix] == 3
        target = one_hot(labels_b[use[folds == 3]], 8).double()
        lengths = one_hot(n[ix], 20).double()
        l, content = layout[ix], actual[ix]
        f = flow[ix][:, list(S.COLUMNS['clean'])].double()
        f = f.sign()*f.abs().log1p()
        baseline = torch.cat((lengths, f, l), 1)
        ib = torch.cat((lengths, l, content), 1)
        extra = torch.cat((ib, r[ix]), 1)
        pub = torch.cat((extra, u[ix]), 1)
        additive = p[ix].square()+u[ix].square()
        aligned = (p[ix]-u[ix]).square()
        jobs = dict(S1=baseline, S2=torch.cat((baseline, content), 1), layout_payload=ib, extra=extra,
                    additive=torch.cat((pub, additive), 1), interaction=torch.cat((pub, aligned), 1))
        results = {name: fit(t, b, target) for name, t in jobs.items()}
        designs[section] = {k: v[2] for k, v in results.items()}
        require(designs[section]['additive']['width'] == designs[section]['interaction']['width'],
                'Unmatched nonlinear control')
        held = ix[~b]
        sub = [records[j] for j in torch.where(use[idx_c])[0].tolist()]
        groups = defaultdict(dict)
        local = []
        for j, (i, v) in enumerate(zip(held.tolist(), sub)):
            group = groups[v['keys']['layout']]
            key = (x[i]+0.).numpy().tobytes()
            if key not in group:
                group[key] = (len(group), i)
            unit, rep = group[key]
            require(codes[i] == codes[rep] and torch.equal(r[i], r[rep]) and
                    torch.allclose(u[i], u[rep], rtol=0, atol=1e-12), 'Invalid context equivalence')
            v.update(ref=int(support[i]), x=unit, scores={k: z[0][j].tolist() for k, z in results.items()})
            for arm, name in [(1, 'S1'), (2, 'S2')]:
                s = v['scores'][name]
                prior = v['out']['clean']
                require(int(np.argmax(s)) == prior['pred'][arm] and
                        abs(s[1]-s[3]-prior['margin'][arm]) <= EPS, 'S linear reconstruction')
            local.append((i, group))
        # For equal L only a different X can change r or u. No feature values are released.
        # Store class responses, not latent vectors. Equal X gives the identity exactly.
        wb, wc = results['extra'][1][-r.shape[1]:], results['interaction'][1][-p.shape[1]:]
        for j, (i, group) in enumerate(local):
            v = sub[j]
            v['alternatives'] = {}
            if support[i] < 2 or not present[i].any() or len(group) == 1:
                continue
            for unit, q in group.values():
                if unit == v['x']:
                    continue
                require(codes[i] == codes[q], 'Donor layout mismatch')
                dr, du = r[q]-r[i], u[q]-u[i]
                dx = -2*p[i]*du
                e = results['extra'][0][j] + dr @ wb
                h = results['interaction'][0][j] + dx @ wc
                require(torch.isfinite(e).all() and torch.isfinite(h).all(), 'Bad donor score')
                v['alternatives'][str(unit)] = dict(extra=e.tolist(), interaction=h.tolist(),
                    changes=[bool(t.abs().max() > EPS) for t in (dr, du, dx)])
    return dict(errors=errors, designs=designs)
