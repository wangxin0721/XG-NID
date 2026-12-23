"""Paired response counts. All interventions hold the original backbone tensors fixed."""
import torch

import directional_loo_checks as c
from xgnid.directional_loo import (MODES, Slots, encode_original, extras, local_inputs, reduce_slots,
    require, stats, through_ordered)


def response(x):
    require(torch.isfinite(x).all(), 'Nonfinite response')
    return x.abs().amax(1) > c.EPS


def counts(changed, owner, graphs):
    return torch.bincount(owner[changed], minlength=graphs)


def boundary(x, y, size):
    return counts(response(x-y), torch.repeat_interleave(torch.arange(len(size)), size), len(size))


def swap_far(t, n):
    """Exchange opposite direction memberships beyond the first two windows and their neighbors."""
    start = n.cumsum(0)-n
    idx = torch.arange(len(t.x))
    pos = idx-start[t.owner]
    first = start+4
    signed = t.d[first.clamp_max(len(idx)-1)]
    use = (pos > 4) & (t.d != signed[t.owner]) & (n[t.owner] >= 6)
    other = torch.full_like(n, len(idx))
    other.scatter_reduce_(0, t.owner[use], idx[use], reduce='amin')
    eligible = other < len(idx)
    d = t.d.clone()
    a, b = first[eligible], other[eligible]
    d[a], d[b] = t.d[b], t.d[a]
    swapped = c.replace(t, d=d)
    require(torch.equal(t.raw.sum(1), swapped.raw.sum(1)) and torch.equal(t.x, swapped.x),
            'Global features changed under direction swap')
    return swapped, eligible


def first_change(x, size, eligible):
    result = torch.zeros_like(size)
    index = (size.cumsum(0)-size)[eligible]
    result[eligible] = response(x[index]).long()
    return result


def observe_remote(net, t, size, message, run, base, out, maxima):
    far = size >= 6
    ip = t.ip.clone()
    ip[size.cumsum(0)[far]-1] += 32
    remote = c.replace(t, ip=ip)
    swapped, eligible = swap_far(t, size)
    out['swap_support'] = eligible.long()
    z = net.sender(t.x).tanh()
    linear = reduce_slots(t, z, directed=False).learned[:, 0]
    u = net.sender(remote.x).tanh()
    altered = reduce_slots(remote, u, directed=False).learned[:, 0]
    step = t.owner[1:] == t.owner[:-1]
    err = c.peak((linear.diff(dim=0)+z.double().diff(dim=0))[step])
    maxima['linear_identity'] = err
    require(err <= c.TOL, 'Linear identity')
    starts = (size.cumsum(0)-size)[far]
    diff = linear-altered
    require(c.peak(diff[starts+1]-diff[starts]) <= c.TOL, 'Linear cancellation')
    first = torch.cat([starts+i for i in (0, 1, 2)])
    out['remote_support'] = far.long()
    for title, alt, ok, controls in (('remote', remote, far, ('local', 'adjacent')),
                                     ('swap', swapped, eligible, ('local', 'adjacent', 'Z2', 'Z4'))):
        for k in controls:
            require(torch.equal(net(alt, k)[first], message[k][first]), title+' negative control '+k)
        for k in ('Z2', 'Z4', 'Z5'):
            updated = net(alt, k)
            value = run(updated)
            name = title+'_'+k
            out[name+'_first'] = first_change(updated-message[k], size, ok)
            out[name+'_step'] = first_change(value.edges-base[k].edges, size-1, ok)
            out[name+'_pair'] = first_change(value.context-base[k].context, (size-2).clamp_min(0), ok)
            if title == 'swap' and k != 'Z5':
                require(not out[name+'_pair'].any() and not out[name+'_step'].any(),
                        'Global control reaches local windows under fixed total')
            out[name+'_message_diff'] = first_change(
                ((updated-message[k]).diff(dim=0))[step], size-1, ok)
    # Mixed differences on the actual shared readout. Fix h while changing only the receiver.
    q = net.query_value(t)
    other = t.x.clone()
    other[:, 1] += .1
    altq = net.query_value(t._replace(x=other))
    h = net.condition(reduce_slots(t, z))
    for kind in ('add', 'product'):
        def contrast(query):
            add = kind == 'add'
            return net.write(query, h, t, add)-net.write(query, torch.zeros_like(h), t, add)
        delta = contrast(altq)-contrast(q)
        maxima[kind+'_mixed'] = c.peak(delta)
        if kind == 'add':
            require(c.peak(delta) < 2e-6, 'Additive mixed difference')
        else:
            out['mixed'] = counts(response(delta), t.owner, len(size))


def source_check(net, t, message, size, data, maxima):
    u = net.sender(t.x).tanh()
    slots = reduce_slots(t, u)
    maxima['deletion'] = c.direct_check(t, u, slots)
    # Explicit reparameterization of the inclusive directional broadcast.
    full = reduce_slots(t, u, remove_u=False, remove_raw=False)
    learned, raw = full.learned.clone(), full.counts.clone()
    learned[:, 0] -= u.double()
    raw[:, 0] -= stats(t.ip)
    equivalent = net.write(net.query_value(t), net.condition(Slots(learned, raw)), t)
    require(torch.equal(equivalent, message['Z5']) and torch.equal(message['Z5'], message['rebuild']),
            'Packet reconstruction or inclusive reparameterization')
    dual = (t.raw[:, :, 0] > 0).all(1)
    two = size[t.owner] == 2
    require(torch.equal(message['Z5'][two], message['adjacent'][two]), 'Two-packet neighbor equality')
    one_way = ~dual[t.owner]
    require(torch.equal(message['Z4'][one_way], message['Z5'][one_way]), 'One direction equality')
    known, valid, _, legal = extras(t)
    # Keep TCP/availability fixed while disabling only the opposite flag ratios.
    mask_only = torch.zeros_like(u)
    mask_only[:, 7] = valid[t.owner, 1-t.d].float()
    masked = net.write(net.query_value(t), net.condition(slots)+mask_only, t)
    data['opp_values'] = counts(response(message['opposite']-masked), t.owner, len(size))
    data['opp_mask'] = counts(response(masked-message['Z5']), t.owner, len(size))
    codes = t.flow[:, 77:82]
    data.update(dual=dual.long(), known=known.sum(1).long(), unknown=(codes == 0).all(1).long(),
                invalid_flags=(~legal).any(1).long(), opp_available=counts(valid[t.owner, 1-t.d], t.owner, len(size)),
                same_peers=counts(t.raw[t.owner, t.d, 0] > 1, t.owner, len(size)))
    for k in MODES:
        require(not message[k][size[t.owner] == 1].count_nonzero(), 'Singleton message '+k)
        data['message_'+k] = counts(response(message[k]), t.owner, len(size))
        if k != 'Z5':
            data['vs_'+k] = counts(response(message['Z5']-message[k]), t.owner, len(size))
    for a, b in (('Z3', 'Z2'), ('Z4', 'Z3'), ('Z2', 'local'), ('Z1', 'local')):
        data[a+'_vs_'+b] = counts(response(message[a]-message[b]), t.owner, len(size))
    x = t.x.clone()
    x[:, 1] += .1
    for k in ('Z1', 'Z5'):
        data['edge_'+k] = counts(response(net(t._replace(x=x), k)-message[k]), t.owner, len(size))


@torch.no_grad()
def inspect_batch(base, head, net, batch):
    t = local_inputs(batch)
    edges = c.chronological(batch)
    size = torch.bincount(t.owner)
    require(torch.equal(size-1, edges[-1]), 'Expected complete chronological chains')
    steps, pairs = size-1, (size-2).clamp_min(0)
    out, maxima = {}, {}
    trunk = encode_original(base, batch)
    legacy = batch.clone()
    legacy[c.FP].edge_attr = legacy[c.FP].edge_attr*7+3
    unchanged = base.packet_encoder(legacy)['packet']
    require(torch.equal(trunk.h2, unchanged), 'Legacy forward contain response')
    maxima['contain_h2'] = c.peak(unchanged-trunk.h2)
    msg = {k: net(t, k) for k in MODES}
    source_check(net, t, msg, size, out, maxima)

    def run(m=None):
        r = through_ordered(base, head, trunk, t, edges, m)
        require(len(r.context) == int(pairs.sum()) == int(r.edges[:, 70].sum()), 'Continuity drift')
        return r
    ref = run()
    active = {k: run(msg[k]) for k in ('Z1', 'local', 'Z2', 'Z3', 'Z4', 'Z5', 'adjacent',
                                       'direction_full', 'protocol', 'opposite', 'extra')}
    for k, r in active.items():
        out[k+'_step'] = boundary(r.edges, ref.edges, steps)
        out[k+'_pair'] = boundary(r.context, ref.context, pairs)
        if k != 'Z5':
            out['vs_'+k+'_step'] = boundary(r.edges, active['Z5'].edges, steps)
            out['vs_'+k+'_pair'] = boundary(r.context, active['Z5'].context, pairs)
    live = active['Z5']
    fixed = head.readout(ref.mean, live.edges, steps)[0]
    cut = encode_original(base, batch, cut=True)
    cut_old, cut_new = (through_ordered(base, head, cut, t, edges, x) for x in (None, msg['Z5']))
    out['cut_step'] = boundary(cut_new.edges, cut_old.edges, steps)
    out['cut_pair'] = boundary(cut_new.context, cut_old.context, pairs)
    out['legacy_contain_removed'] = boundary(cut_old.nodes, ref.nodes, size)
    out['h2'] = boundary(live.nodes, ref.nodes, size)
    out['edge_value'] = boundary(live.edge_value, ref.edge_value, steps)
    for k, delta in (('message', msg['Z5']), ('h2', live.nodes-ref.nodes),
                     ('step', live.edges-ref.edges), ('edge_value', live.edge_value-ref.edge_value),
                     ('context', live.context-ref.context), ('fixed_query', fixed-ref.residual),
                     ('residual', live.residual-ref.residual), ('scores', live.logits-ref.logits)):
        maxima[k] = c.peak(delta)
        if k in ('fixed_query', 'residual', 'scores'):
            require(not delta[size == 1].count_nonzero(), 'Singleton equality')
            out[k] = response(delta).long()
    out['message_diff'] = boundary(msg['Z5'][edges[1]], msg['Z5'][edges[0]], steps)
    observe_remote(net, t, size, msg, run, active, out, maxima)
    return {k: v.tolist() for k, v in out.items()}, maxima
