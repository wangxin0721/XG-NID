"""H2 and Ordered responses only. No class prediction path."""
import numpy as np
import torch
from torch.nn import functional as F

from directional_loo_checks import chronological
from dpti_replay import check
from xgnid.directional_loo import local_inputs
from xgnid.ordered_transition_readout import attach_continuity
from xgnid.packet_pooling import ordered_mean_pool
from xgnid.packet_roles import EPS


@torch.no_grad()
def observe(net, batch, delta):
    check(not any(m.training for m in net.modules()) and not any(p.requires_grad for p in net.parameters()),
          "Expected frozen encoder")
    t = local_inputs(batch)
    src,dst,meta,lengths = chronological(batch)
    n = len(lengths)
    check(torch.equal(lengths+1, batch["packet"].ptr.diff()) and torch.equal(dst, src+1)
          and torch.equal(src, torch.where(t.owner[1:] == t.owner[:-1])[0]), "Broken chain")
    shift = torch.as_tensor(delta, dtype=torch.double)
    check(shift.shape == (len(t.d),2,5) and torch.isfinite(shift).all(), "Invalid role input")
    by_direction = torch.zeros(2*n, 2, 5, dtype=shift.dtype)
    by_direction.index_add_(0, 2*t.owner+t.d, shift)
    check(by_direction.abs().max() <= 1e-10, "Directional mean leakage")
    _, h2 = net.depths(net.packet_encoder, batch)
    h2 = h2 + net.message(t, "Z2")
    def view(z):
        base = ordered_mean_pool(z, t.owner, n)
        edges = attach_continuity(torch.cat((z[dst]-z[src], meta), 1), src, dst, lengths)
        both = torch.where(edges[:,70] == 1)[0]
        check(len(both) == int((lengths-1).clamp_min(0).sum()), "Continuous windows")
        captured = []
        hook = net.readout.context.register_forward_hook(lambda m, inputs, out: captured.append(F.gelu(out)))
        try:
            ordered = net.readout(base, edges, lengths)[0]
        finally:
            hook.remove()
        pair = captured[0] if captured else z.new_empty((0,16))
        check(len(pair) == len(both) and all(torch.isfinite(v).all() for v in (edges, pair, ordered)),
              "Ordered nonfinite or missing")
        return edges[:,:64], pair, ordered, t.owner[src[both]]
    zero = view(h2)
    actual, surrogate = [view(h2+F.pad(w.float(), (0,59))) for w in shift.unbind(1)]
    def changed(a,b,idx):
        return torch.bincount(idx[(a-b).abs().amax(1) > EPS], minlength=n).numpy().astype("u1")
    result = {}
    for prefix, ref in (("",zero),("beyond_",surrogate)):
        for key, j, owner in (("edge",0,t.owner[src]),("pair",1,actual[3]),("ordered",2,torch.arange(n))):
            result[prefix+key] = changed(actual[j],ref[j],owner)
    return result
