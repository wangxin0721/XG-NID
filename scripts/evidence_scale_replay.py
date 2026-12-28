"""Frozen M2 pre-classification replay. Interventions affect only the additional H2 write."""
import torch
from torch.nn import functional as F
from torch_geometric.nn import global_mean_pool

from dpti_replay import check
from evidence_scale_match import inspect
from xgnid.evidence_scales import EPS, TOL, factors, intervals, scalar_residual, write
from xgnid.ordered_transition_readout import attach_continuity
from xgnid.packet_pooling import ordered_mean_pool

TESTS = ["layout", "p1", "p2", "p3", "mixed", "ordinary", "donor", "swap"]
READOUTS = ["pool", "ordered", "joint"]
COUNTS = ["available", "complete", "layout_nz", "payload_nz", "beyond",
          "donor_windows", "swap_windows", "donor_mean", "swap_mean"]
AMPLITUDES = ["layout_peak", "payload_peak", "ordinary_peak", "beyond_peak"]


def replay(net, batch, t, edges, h1, h2):
    size = batch.num_graphs
    src, dst, meta, lengths = edges
    flow = global_mean_pool(net.flow_encoder(batch)["flow"], batch["flow"].batch, size=size)
    first = ordered_mean_pool(h1, t.owner, size)

    def view(value):
        second = net.packet_pool(flow, value, t.owner, size)[0]
        pool = net.cross_layer(torch.cat((first, second), 1))
        edge = value[dst]-value[src]
        steps = attach_continuity(torch.cat((edge, meta), 1), src, dst, lengths)
        left = torch.where(steps[:, 70] == 1)[0]
        capture = []
        hook = net.readout.context.register_forward_hook(
            lambda module, args, output: capture.append(F.gelu(output)))
        try:
            delta = net.readout(ordered_mean_pool(value, t.owner, size), steps, lengths)[0]
        finally:
            hook.remove()
        pair = capture[0] if capture else edge.new_empty((0, 16))
        check(len(pair) == len(left) == int((lengths-1).clamp_min(0).sum())
              and all(torch.isfinite(z).all() for z in (pool, delta, edge, pair, pool+delta)),
              "Invalid pre-classification readout")
        return torch.stack((pool, delta, pool+delta), 1), edge, pair, t.owner[src[left]]
    return view


@torch.no_grad()
def measure(net, batch, donor, swap):
    check(not any(m.training for m in net.modules()) and not any(p.requires_grad for p in net.parameters()),
          "Unfrozen M2")
    t, n, edges = inspect(batch)
    owner, size = t.owner, batch.num_graphs
    present = t.x[:, 3].bool()

    def local(hist):
        a, b = factors(net.message.query, t.x, t.d, hist)
        return a, intervals(owner, present, b, True)

    layout, p = local(t.x[:, 4:])
    base = intervals(owner, present, layout, False)
    m = local(donor)[1].pure
    s = local(swap)[1].pure
    l, z, u = base.pure, p.pure, p.ordinary
    check(torch.equal(z[:, 0], u[:, 0]) and torch.equal(base.support, p.support),
          "Local control drift")
    residual = scalar_residual(z, u)
    check(residual[:, 0].abs().max() <= TOL, "Single scale not scalar")
    ix = torch.arange(1, 4)
    complete = p.support == ix

    def total(values):
        return values.new_zeros((size, 3)).index_add_(0, owner, values)
    def peak(values):
        return torch.segment_reduce(values.abs().amax(-1), "max", lengths=n)
    def nonzero(values):
        return total((values.abs().amax(-1) > EPS).long())
    def mean_changed(diff):
        pooled = diff.new_zeros(size, 3, 8).index_add_(0, owner, diff)/n[:, None, None]
        return pooled.abs().amax(-1) > EPS

    counts = [total((p.support > 0).long()), total(complete.long()), nonzero(l), nonzero(z),
              nonzero(residual), nonzero(z-m), nonzero(z-s), mean_changed(z-m), mean_changed(z-s)]
    out = {k:v.byte().numpy() for k,v in zip(COUNTS, counts)}
    out.update({k:peak(v).numpy() for k,v in zip(AMPLITUDES, (l, z, u, residual))})
    h1, h2 = net.depths(net.packet_encoder, batch)
    h2 = h2+net.message(t, "Z2")
    view = replay(net, batch, t, edges, h1, h2)
    original = view(h2)
    stages = [original]+[view(h2+write(l, z, k)) for k in range(4)]
    comparisons = list(zip(stages[1:], stages[:-1]))
    for alt in (z*complete[..., None], u, m, s):
        comparisons.append((stages[-1], view(h2+write(l, alt))))

    def change(x, y, idx):
        return torch.bincount(idx[(x-y).abs().amax(1) > EPS], minlength=size)
    out["gaps"] = torch.stack([(a[0]-b[0]).abs().amax(2) for a,b in comparisons], 1).numpy()
    out["edges"] = torch.stack([change(a[1], b[1], owner[edges[0]])
                                for a,b in comparisons], 1).byte().numpy()
    out["pairs"] = torch.stack([change(a[2], b[2], a[3])
                                for a,b in comparisons], 1).byte().numpy()
    return out
