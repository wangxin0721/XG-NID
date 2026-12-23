"""Z diagnostics. No optimizers, data loaders or classification objectives."""
from copy import deepcopy
from hashlib import sha256
from statistics import median
from time import perf_counter

import torch
from torch_geometric.data import Batch

from audit_flow_behavior_paths import chain
from run_packet_transition_readout import chronological_edges, encode
from xgnid.directional_loo import (DirectionalLOO, MODES, aggregate, encode_original,
    local_inputs, rebuilt, reduce_slots, require, stats, through_ordered)
from xgnid.model import FLOW_TO_PACKET as FP, PACKET_TO_FLOW as PF

EPS = 1e-7
TOL = 1e-10


def peak(v):
    return float(v.detach().abs().max()) if v.numel() else 0.


def fingerprint(*models):
    h = sha256()
    for model in models:
        require(all(not m.training for m in model.modules()) and
                all(not p.requires_grad and p.grad is None for p in model.parameters()),
                'Unfrozen parameter, BN or training flag')
        for k, v in model.state_dict().items():
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def chronological(batch):
    i, j, data, n, _ = chronological_edges(batch)
    return tuple(torch.from_numpy(a) for a in (i, j, data, n))


def toy(n, pattern='mixed'):
    gen = torch.Generator().manual_seed(42+n)
    g = chain(n, gen)
    i = torch.arange(n)
    d = i % 2 if pattern == 'mixed' else i*0 + int(pattern == 'reverse')
    length = (i*3+1) % 11
    length[0] = 0
    a = torch.stack((d, length+40+i, length+20, length), 1).float()
    g[FP].edge_attr = a
    g[PF].edge_attr = a.clone()
    x = torch.randint(256, (n, 1500), generator=gen).float()
    x[torch.arange(1500)[None, :] >= length[:, None]] = 0
    if n > 1:
        x[1].zero_()   # observed zero bytes, not padding or an absent packet
    g['packet'].x = x
    flow = torch.zeros(1, 82)
    flow[0, 79] = 1
    for k in (0, 1):
        where = d == k
        flow[0, 1+3*k] = where.sum()
        flow[0, 2+3*k] = a[where, 1].sum()
        flow[0, 30+8*k] = int(where.any())
        flow[0, 34+8*k] = where.sum()
    g['flow'].x = flow
    return g


def synthetic_batch():
    return Batch.from_data_list([toy(n) for n in range(1, 21)]+[toy(3, 'same'), toy(6, 'reverse')])


def direct_check(t, u, slots):
    """Independent deletion by within-flow index, no subtraction. Audit only."""
    sizes = torch.bincount(t.owner)
    pos = torch.arange(len(u))-(sizes.cumsum(0)-sizes)[t.owner]
    err = 0.
    for i in range(int(sizes.max())):
        keep = pos != i
        direction = t.d[~keep]
        k = 2*t.owner[keep]+t.d[keep]
        j = 2*t.owner[~keep]
        sel = torch.stack((j+direction, j+1-direction), 1)
        z = aggregate(u[keep].double(), k, 2*len(sizes))[sel]
        b = aggregate(stats(t.ip[keep]), k, 2*len(sizes))[sel]
        err = max(err, peak(z-slots.learned[~keep]))
        require(torch.equal(b, slots.counts[~keep]), 'Integer self exclusion')
    require(err <= TOL, 'Learned exclusion')
    return err


def replace(t, *, x=None, d=None, ip=None):
    d = d if d is not None else t.d
    if x is None and ip is not None:
        x = t.x.clone()
        x[:, 0] = ip.float().log1p()/10
    x = x if x is not None else t.x
    ip = ip if ip is not None else t.ip
    return t._replace(x=x, d=d, ip=ip, raw=rebuilt(t.owner, d, ip, len(t.flow)))


@torch.no_grad()
def deletion630(net):
    checked, worst = 0, 0.
    for n in range(1, 21):
        t = local_inputs(Batch.from_data_list([toy(n)]))
        u = net.sender(t.x).tanh()
        initial = reduce_slots(t, u)
        for j in range(n):
            x, ip, d = t.x.clone(), t.ip.clone(), t.d.clone()
            x[j, 1] += .2
            ip[j] += 17
            d[j] = 1-d[j]
            for alt in (replace(t, x=x), replace(t, ip=ip), replace(t, d=d)):
                v = net.sender(alt.x).tanh()
                got = reduce_slots(alt, v)
                other = torch.arange(n) != j
                for k in (0, 1):
                    mask = other & (alt.d == (alt.d[j] ^ k))
                    r = int(t.d[j] != alt.d[j]) ^ k
                    # Direction change merely exchanges the two relative slots.
                    a, b = v[mask].double().sum(0), stats(alt.ip[mask]).sum(0)
                    worst = max(worst, peak(got.learned[j, k]-a), peak(initial.learned[j, r]-a))
                    require(torch.equal(got.counts[j, k], b) and torch.equal(initial.counts[j, r], b),
                            'Synthetic deletion')
                checked += 1
    require(worst <= TOL and checked == 630, 'Synthetic exclusion failure')
    return dict(perturbations=checked, max_error=worst, integer_exact=True)


def legacy_gat(base, batch):
    """Actual features/weights at both depths, plus gradients on a disposable copy."""
    pe, result = base.packet_encoder, {}
    with torch.no_grad():
        x = {k: batch[k].x.float() for k in ('flow', 'packet')}
        h = pe.convs1(x, pe._edge_index_dict(batch), edge_attr_dict=pe._edge_attr_dict(batch))
        h = pe._apply_nodewise_ops(h, pe.bns1, pe.relus1)
    for k, conv, source in (('H1', pe.convs1, x), ('H2', pe.convs2, h)):
        copy = deepcopy(conv.convs[FP]).requires_grad_(True)
        inputs = source['flow'], source['packet']
        attr = batch[FP].edge_attr.float().clone().requires_grad_(True)
        v, (_, alpha) = copy(inputs, batch[FP].edge_index, attr, return_attention_weights=True)
        v.square().mean().backward()
        require((alpha == 1).all() and attr.grad is not None and peak(attr.grad) == 0, 'Legacy attention')
        result[k] = dict(attention=[float(alpha.detach().min()), float(alpha.detach().max())],
                         edge_attribute_gradient=peak(attr.grad),
                         parameters=sum(p.numel() for p in copy.parameters()),
                         nonzero=sum(int(torch.count_nonzero(p.grad)) for p in copy.parameters()
                                     if p.grad is not None))
    return result


def gradient_counts(module, loss):
    gradients = torch.autograd.grad(loss, tuple(module.parameters()), allow_unused=True, retain_graph=True)
    by_tensor = {}
    for (k, p), v in zip(module.named_parameters(), gradients):
        require(v is None or torch.isfinite(v).all(), 'Invalid gradient')
        by_tensor[k] = dict(size=p.numel(), reached=v is not None,
                            active=0 if v is None else int(torch.count_nonzero(v)),
                            norm=0. if v is None else float(v.norm()))
    return dict(total=sum(v['size'] for v in by_tensor.values()),
                nonzero=sum(v['active'] for v in by_tensor.values()), tensors=by_tensor)


def gradients(base, head, batch):
    t, edges = local_inputs(batch), chronological(batch)
    before = fingerprint(base, head)
    with torch.no_grad():
        trunk = encode_original(base, batch)
        old = through_ordered(base, head, trunk, t, edges)
        ref = encode(base, batch, 'cpu')[0]
        require(torch.equal(ref.flow, trunk.flow) and torch.equal(ref.packet_mean, old.mean)
                and torch.equal(ref.transitions, old.edges[:, :70])
                and torch.equal(head.fusion(ref.flow, ref.packet+old.residual)[0], old.logits),
                'Historical encode mismatch')
    audit = dict(gat=legacy_gat(base, batch), modes={})
    for name in ('zero', *MODES):
        net = DirectionalLOO(zero=name == 'zero').eval()
        m = net(t, 'Z5' if name == 'zero' else name)
        r = through_ordered(base, head, trunk, t, edges, m)
        if name == 'zero':
            require(all(torch.equal(a, b) for a, b in zip(old, r)), 'Zero bypass')
        g = gradient_counts(net, r.logits.square().mean())
        audit['modes'][name] = g
        if name == 'zero':
            require(g['nonzero'] == g['tensors']['output.weight']['active'] > 0, 'Zero gradient order')
        if name == 'Z5':
            require(len(r.context) > 0, 'Need consecutive edges')
            for key, value in (('two_step', r.context), ('ordered', r.residual)):
                audit[key] = gradient_counts(net, value.square().mean())
            # Attribute the final scores through the actual graph, not only through the norm of m.
            audit['paths_live'] = all(s['active'] for p in (g, audit['two_step'], audit['ordered'])
                                      for s in p['tensors'].values())
    require(before == fingerprint(base, head), 'Frozen state drift')
    audit.update(frozen_sha256=before, bn_eps=base.packet_encoder.bns2['packet'].eps,
                 frozen_parameters=sum(p.numel() for m in (base, head) for p in m.parameters()),
                 zero_exact=True, matches_original=True)
    return audit


@torch.no_grad()
def benchmark(base, head, batch):
    """Paired, CPU wall time including local feature construction only in the augmented path."""
    edges = chronological(batch)
    net = DirectionalLOO(False).eval()
    t = local_inputs(batch)
    samples = {'Z0': [], 'Z6': []}
    for j in range(9):
        for name in (('Z0','Z6') if j % 2 == 0 else ('Z6','Z0')):
            start = perf_counter()
            trunk = encode_original(base, batch)
            msg = None if name == 'Z0' else net(local_inputs(batch))
            through_ordered(base, head, trunk, t, edges, msg)
            elapsed = 1000*(perf_counter()-start)
            if j >= 2:
                samples[name].append(elapsed)
    med = {k: median(x) for k,x in samples.items()}
    return dict(milliseconds=samples, median_ms=med, ratio=med['Z6']/med['Z0'],
                graphs=batch.num_graphs, packets=len(t.x), single_thread=True,
                scope='Matched forwards, excludes graph IO and chronological metadata, includes observation hooks')
