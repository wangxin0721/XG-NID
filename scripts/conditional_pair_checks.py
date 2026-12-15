"""Numerical, counterfactual and gradient checks. Never step an optimizer."""
from copy import deepcopy
import math

import torch
from torch.nn import functional as F

from conditional_pair_inputs import sha, windows_at
from dpti_replay import check
from xgnid.conditional_pair import (ARMS, ATOL, auxiliary, class_directions, direct,
                                   four_scores, mixed)


def maximum(x):
    return float(x.detach().abs().max())


def algebra(module, u, v, q):
    scores = four_scores(module, u, v, q)
    d = mixed(scores)
    errors = dict(additive=maximum(mixed(four_scores(module, u, v, q, False))),
                  direct=maximum(d - direct(module, u, v, q)))
    def swap(x):
        return torch.cat(x.chunk(2)[::-1])
    def duplicate(x):
        return x[:len(q)].repeat(2, 1)
    for key, a, b, expected in [('swap_flow', swap(u), v, -d), ('swap_packet', u, swap(v), -d),
                                ('swap_both', swap(u), swap(v), d),
                                ('same_flow', duplicate(u), v, 0), ('same_packet', u, duplicate(v), 0)]:
        errors[key] = maximum(mixed(four_scores(module, a, b, q)) - expected)
    check(all(x <= ATOL for x in errors.values()), 'Mixed score algebra failed ' + str(errors))
    return scores, errors


@torch.no_grad()
def synthetic(module):
    test = deepcopy(module)
    test.out.weight.zero_()
    test.out.weight[0, 0] = 1
    u, v, q = torch.zeros(2, 16), torch.zeros(2, 16), torch.zeros(1, 64)
    u[:, 0] = torch.tensor([2., -1.])
    v[:, 0] = torch.tensor([1., 3.])
    q[0, 0] = 1
    z, errors = algebra(test, u, v, q)
    check(mixed(z).item() == -6., 'Wrong synthetic sign or magnitude')
    return dict(scores=z[0].tolist(), mixed=mixed(z).item(), errors=errors)


def gather(f, idx):
    n = f['lengths']
    return f['clean_flow'][idx], windows_at(f['clean_x'], n, f['offsets'], idx), n[idx]


@torch.no_grad()
def ordered_base(model, f):
    parts = []
    for start in range(0, len(f['lengths']), 512):
        s = slice(start, start+512)
        off = int(f['offsets'][start])
        n = f['lengths'][s]
        edges = f['transitions'][off:off+int(n.sum())]
        parts.append(f['packet'][s] + model.readout(f['packet_mean'][s], edges, n)[0])
    return torch.cat(parts)


def basis(model, f, rows):
    indices = sorted(range(len(rows)), key=lambda i: sha(('basis|' + rows[i][0]).encode()))[:512]
    q, norms = class_directions(model.fusion, f['flow'][indices], f['base'][indices])
    return q, dict(norms=norms.tolist(), ids_sha256=sha(''.join(rows[i][0] for i in indices).encode()),
                   q_sha256=sha(q.numpy().tobytes()))


@torch.no_grad()
def zero_check(model, f, head):
    opened = deepcopy(head)
    opened.live.out.weight[:16].add_(.125*torch.eye(16))
    copies = {a: deepcopy(head) for a in ARMS[1:]}
    totals = dict.fromkeys(ARMS, 0)
    empty, nonzero, gap = 0, 0, 0.
    for idx in torch.arange(len(f['lengths'])).split(512):
        args = gather(f, idx)
        flow, packet = f['flow'][idx], f['base'][idx]
        ref = model.fusion(flow, packet)[0]
        check(torch.isfinite(ref).all(), 'Invalid Ordered logits')
        totals['G0'] += len(idx)
        for name, clone in copies.items():
            delta = clone(*args)
            z = model.fusion(flow, packet+delta)[0]
            check(not delta.count_nonzero() and torch.equal(ref, z), 'Nonzero initial correction')
            gap = max(gap, maximum(ref-z))
            totals[name] += int((ref.argmax(1) == z.argmax(1)).sum())
        skip = args[-1] == 0
        delta = opened(*args)
        modified = model.fusion(flow, packet+delta)[0]
        check(not delta[skip].count_nonzero() and torch.equal(ref[skip], modified[skip]), 'Empty bypass')
        nonzero += int(delta[~skip].abs().amax(1).gt(0).sum())
        empty += int(skip.sum())
    check(empty and nonzero, 'Degenerate bypass probe')
    return dict(exact_train_matches=totals, max_score_error=gap, opened_empty_exact=empty,
                opened_nonempty_changed_residual=nonzero)


def diagnostic_block(head, f, q, y, idx):
    args = gather(f, idx)
    u, v = head.live.encode(*args)
    scores, errors = algebra(head.live, u, v, q[y])
    gaps = {'delta': mixed(scores)}
    # Mask *standardized* columns only in the disposable sensitivity analysis.
    for name, block in (('no_time_payload', slice(68, 70)), ('metadata_only', slice(0, 64))):
        x = args[1].clone()
        x[:, block] = 0
        _, masked = head.live.encode(args[0], x, args[2])
        gaps[name] = mixed(four_scores(head.live, u, masked, q[y]))
    check(all(torch.isfinite(g).all() for g in gaps.values()), 'Nonfinite mixed difference')
    return args, {name: gap.detach().tolist() for name, gap in gaps.items()}, errors


def gradients(model, f, q, head, pairs, labels, signs):
    check(len(pairs) > 0, 'No eligible pairs for the probe')
    probe = deepcopy(head)
    idx = torch.cat(pairs.T.unbind())
    args = gather(f, idx)
    y = labels[idx]
    check(torch.equal(*y.chunk(2)), 'Cross-class auxiliary')
    u, v = probe.live.encode(*args)
    s = four_scores(probe.live, u, v, q[y[:len(pairs)]])
    additive = four_scores(probe.live, u, v, q[y[:len(pairs)]], False)
    p = f['base'][idx] + probe(*args)
    logp = model.fusion(f['flow'][idx], p)[0]
    losses = dict(NLL=F.nll_loss(logp, y), G2=auxiliary('G2', s),
                  G3=auxiliary('G3', s), G4=auxiliary('G4', s, signs),
                  G3_additive=auxiliary('G3', additive))
    params = dict(probe.live.named_parameters())
    result, vectors = {}, {}
    for key, loss in losses.items():
        grad = torch.autograd.grad(loss, tuple(params.values()), retain_graph=True)
        grad = {k: t.detach().flatten().double() for k, t in zip(params, grad)}
        norms = {name: float(torch.cat([g for k, g in grad.items() if k.startswith(name+'.')]).norm())
                 for name in ('flow', 'packet', 'out')}
        check(math.isfinite(float(loss.detach())) and all(math.isfinite(v) for v in norms.values()),
              'Nonfinite gradient')
        if key == 'G3_additive':
            check(max(norms.values()) <= ATOL, 'G3 additive component received nonzero supervision')
        else:
            check(min(norms.values()) > 0, 'Gradient disconnected ' + key)
        vectors[key] = torch.cat(list(grad.values()))
        result[key] = dict(loss=float(loss.detach()), gradient_l2=norms)
    cos = {a+'_'+b: float(F.cosine_similarity(vectors[a], vectors[b], dim=0))
           for a, b in [('NLL','G2'),('NLL','G3'),('NLL','G4'),('G2','G3'),('G3','G4')]}
    check(maximum(vectors['G3']-vectors['G4']) > 0, 'Orientation probe ineffective')
    check(all(p.grad is None for p in probe.initial.parameters()), 'Frozen initial gradient')
    return dict(pairs=len(pairs), indices_sha256=sha(pairs.numpy().tobytes()),
                plus=int((signs > 0).sum()), results=result, cosine=cos)
