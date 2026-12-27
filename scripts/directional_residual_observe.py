"""Train-only structural probes, without classification metrics or parameter updates."""
import torch

from directional_loo_checks import chronological
from directional_residual_checks import EPS, TOL, direct_error, peak
from dpti_replay import check
from xgnid.directional_loo import local_inputs, encode_original, through_ordered
from xgnid.directional_residual import residuals, inject


def nonzero(x):
    return x.abs().amax(1) > EPS


def cyclic(t, prefix=0):
    """Shift senders within (flow, availability, direction), independent of their values."""
    key = 4*t.owner+2*t.x[:, 3].long()+t.d
    sizes = torch.bincount(key, minlength=4*len(t.flow))
    # Arrival rank within a cell. Only four roles, no sorting or dense adjacency.
    hits = torch.nn.functional.one_hot(key % 4, 4)
    order = torch.arange(len(key))
    counts = hits.cumsum(0)
    starts = torch.where(torch.cat((torch.tensor([True]), t.owner.diff() != 0)))[0]
    local = counts-(counts-hits)[starts][t.owner]
    rank = local[order, key % 4]-1
    offset = sizes.cumsum(0)-sizes
    grouped = torch.empty_like(key)
    grouped[offset[key]+rank] = order
    fixed = order-starts[t.owner] < prefix
    skip = torch.bincount(key[fixed], minlength=len(sizes))[key]
    position = skip+(rank-skip+1) % (sizes[key]-skip).clamp_min(1)
    perm = grouped[offset[key]+torch.where(fixed, rank, position)]
    check(torch.equal(key[perm], key) and (torch.bincount(perm, minlength=len(key)) == 1).all(),
          "Invalid within-role shift")
    return perm


@torch.no_grad()
def observe(net, batch):
    t = local_inputs(batch)
    edges = chronological(batch)
    src, dst, _, lengths = edges
    g, d, size = t.owner, t.d, len(t.flow)
    n = torch.bincount(g, minlength=size)
    check(torch.equal(lengths, n-1), "Incomplete edge evidence")
    layer = net.message
    sender = layer.sender(t.x).tanh()
    meta = layer.sender(torch.cat((t.x[:, :4], torch.zeros_like(t.x[:, 4:])), 1)).tanh()
    alt = sender[cyclic(t)]
    c, aux = residuals(t, src, dst, sender, diagnostics=True, meta=meta, shifted=alt)
    oracle_error = direct_error(t, sender, c, int(n.argmax()))
    identity = peak(c.identity_error)
    unchanged = (sender == alt).all(1)
    fixed_error = peak((c.linear-aux["shifted_a"])[unchanged])
    check(max(oracle_error, identity, fixed_error) <= TOL, "Deletion or first-order mismatch")
    check(not c.exchangeable[n[g] < 3].any() and not c.eligible_edge[n[g] < 5].any()
          and not (c.eligible_edge & ~c.exchangeable).any()
          and not (c.varied & ~c.eligible_edge).any()
          and not c.linear[~c.exchangeable].any() and not c.pair[~c.varied].any(),
          "Structural bypass failed")

    base, directional = layer(t, "Z2"), layer(t, "direction_full")
    a = inject(layer, t, base, c.linear)
    b = inject(layer, t, base, c.pair)
    both = inject(layer, t, base, c.linear+c.pair)
    shift = inject(layer, t, base, aux["shifted"])
    check(torch.equal(b[~c.varied], base[~c.varied]) and torch.equal(a[~c.exchangeable], base[~c.exchangeable]),
          "Unavailable residual changed message")
    trunk = encode_original(net, batch)
    before, after = [through_ordered(net, net, trunk, t, edges, m) for m in (base, b)]
    for value in (sender, c.pair, c.unprojected, c.uncentered, *aux.values(), a, b, both,
                  directional, *before, *after):
        check(torch.isfinite(value).all(), "Nonfinite response")
    owner = g[src]
    connected = before.edges[:, 70].bool()
    check(torch.equal(connected, after.edges[:, 70].bool()) and
          torch.equal(torch.bincount(owner[connected], minlength=size), (n-2).clamp_min(0)),
          "Continuous pairs changed")
    def count(mask, ids=g):
        return torch.bincount(ids[mask], minlength=size)
    f = t.x[:, 3].bool()
    metrics = dict(n=n, filled=count(f), n0=count(d == 0), filled0=count(f & (d == 0)),
                   switches=count(d[src] != d[dst], owner))
    node_masks = dict(
        exchange=c.exchangeable, eligible_edge=c.eligible_edge, varied=c.varied,
        linear=nonzero(c.linear), only_expectation=nonzero(c.unprojected),
        no_type_center=nonzero(c.uncentered), pair=nonzero(c.pair),
        free=nonzero(aux["free"]), free_delta=nonzero(c.pair-aux["free"]),
        reverse_delta=nonzero(c.pair-aux["reverse"]), payload_delta=nonzero(c.pair-aux["metadata"]),
        m4_vs_m2=nonzero(directional-base), write_a=nonzero(a-base), write_b=nonzero(b-base),
        write_ab=nonzero(both-base), ab_vs_a=nonzero(both-a),
        changed_sender=~unchanged)
    metrics.update({k: count(x) for k, x in node_masks.items()})
    actual_change = count(~unchanged) > 0
    control = unchanged & actual_change[g]
    metrics["comparable"] = count(control)
    metrics["order_witness"] = count(control & nonzero(c.pair-aux["shifted"]))

    # Both endpoints and each immediate neighbor must be unaffected.
    stable = unchanged.clone()
    stable[src] &= unchanged[dst]
    stable[dst] &= unchanged[src]
    far = stable[src] & stable[dst] & actual_change[owner]
    diff = b-shift
    metrics["far_edges"] = count(far, owner)
    metrics["far_witness"] = count(far & nonzero(diff[dst]-diff[src]), owner)
    # A separate, fixed-prefix control supplies comparable windows even when a
    # full rotation moves every packet. Never replace the original denominator.
    tail = sender[cyclic(t, prefix=4)]
    anchored = residuals(t, src, dst, tail)
    starts = n.cumsum(0)-n
    prefix = torch.arange(len(g))-starts[g] < 4
    fixed_error = max(fixed_error, peak((c.linear-anchored.linear)[prefix]))
    check(fixed_error <= TOL and torch.equal(sender[prefix], tail[prefix]), "Prefix drift")
    changed_tail = count((sender != tail).any(1)) > 0
    anchor = (src == starts[owner]+1) & changed_tail[owner]
    anchored_delta = b-inject(layer, t, base, anchored.pair)
    metrics["prefix_available"] = count(anchor, owner)
    metrics["prefix_witness"] = count(anchor & nonzero(anchored_delta[dst]-anchored_delta[src]), owner)
    metrics["transition"] = count(nonzero(after.edges[:, :64]-before.edges[:, :64]), owner)
    metrics["step"] = count(nonzero(after.edge_value-before.edge_value), owner)
    metrics["continuous"] = count(nonzero(after.context-before.context), owner[connected])
    metrics["ordered"] = nonzero(after.residual-before.residual).long()
    check(not ((metrics["varied"] == 0) & ((metrics["transition"] > 0) | (metrics["ordered"] > 0)
               | (metrics["continuous"] > 0))).any(), "Null context leaked into Ordered")
    # Keep peak ratios as diagnostic magnitudes only. A zero denominator has no ratio.
    def by_flow(x):
        v = x.abs().amax(1)
        return torch.zeros(size, dtype=x.dtype).scatter_reduce_(0, g, v, reduce="amax")
    amplitudes = torch.stack([by_flow(v).double() for v in (base, a-base, b-base, c.pair)], 1)
    limits = [oracle_error, identity, fixed_error]
    return ({k: value.numpy() for k, value in metrics.items()}, amplitudes.numpy(), limits)
