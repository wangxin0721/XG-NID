"""Pure tensor interventions on existing Row and Pair checkpoints. No fitting."""
import numpy as np
import torch
from torch.nn import functional as F

from directional_cf_inputs import frozen
from directional_joint_report import sha
from directional_joint_train import EVAL
from dpti_replay import check, dump
from run_directional_counterfactual import block
from xgnid.paired_fusion import marginals

ARMS = ("Row", "Pair")
EPOCH = {"last":40, "best":34}
VIEWS = ("row", "pair", "flow", "packet", "equal", "flat_row", "flat_pair", "off",
         "single_row", "single_pair", "roll_row", "roll_pair",
         "donor_row", "donor_pair", "add_row", "add_pair")
STATS = ("tv_f", "tv_p", "removed_f", "removed_p", "row_norm", "pair_norm", "cosine",
         "write_change", "single_change", "roll_change", "identity_error")
EPS = 1.e-8


def ordered_inputs(net, args):
    """Read actual cross-layer and Ordered tensors. Alter only the residual's p input."""
    seen = {}
    def cross(layer, inputs, output):
        seen["cross"] = output
    def readout(layer, inputs):
        seen["ordered"] = inputs
    def fusion(layer, inputs):
        seen["fusion"] = inputs
    hooks = [net.cross_layer.register_forward_hook(cross),
             net.readout.register_forward_pre_hook(readout), net.fusion.register_forward_pre_hook(fusion)]
    try:
        native = net(*args)
    finally:
        for hook in hooks:
            hook.remove()
    f, p, gate, z = net.fusion.inputs(*seen["fusion"])
    query, steps, lengths = seen["ordered"]
    left = torch.where(steps[:, 70].bool())[0]
    counts = (lengths-1).clamp_min(0)
    check(len(left) == int(counts.sum()), "Non-contiguous sequence")
    # At the last eligible left edge wrap the right index to the first right edge.
    right = left+1
    if len(left):
        ends = counts[counts > 0].cumsum(0)
        starts = torch.cat((ends.new_zeros(1), ends[:-1]))
        order = torch.arange(len(left), device=f.device)+1
        order[ends-1] = starts
        right = right[order]
    one = steps.clone()
    one[:, 70] = 0
    single = net.readout(query, one, lengths)[0]
    roll = net.readout(query, steps, lengths, context_right=right)[0]
    def replace(delta, eligible):
        changed = net.fusion.packet_projection(seen["cross"]+delta)
        return torch.where(eligible[:, None], changed, p)
    return (f, p, gate, z, replace(single, counts > 0), replace(roll, counts > 1)), native


def subtraction(res, f, p, gate):
    q, u, k, v = (F.layer_norm(x, (32,))*res.scale[i]+res.offset[i]
                  for i, x in enumerate((f, f, p, p)))
    a, b = marginals(gate)
    kernel = torch.exp(-.5*(q[:, :, None]-k[:, None, :]).square())
    val = torch.tanh(u[:, :, None]+v[:, None, :])
    r = (kernel*b[:, None, :]).sum(2)
    c = (kernel*a[:, :, None]).sum(1)
    mean = (r*a).sum(1, keepdim=True)
    df = .5*(val*((mean-c)*b)[:, None, :]).sum(2)
    dp = .5*(val*((mean-r)*a)[:, :, None]).sum(1)
    return df, dp, .5*(a-1/32).abs().sum(1), .5*(b-1/32).abs().sum(1)


@torch.no_grad()
def intervene(head, inputs, donor):
    f, p, gate, z, single, roll = inputs
    fd, pd = donor
    res = head.residual
    rr = res.messages(f, p, gate, "Row")
    pp = res.messages(f, p, gate, "Pair")
    row, pair = res.project(*rr), res.project(*pp)
    df, dp, tf, tp = subtraction(res, f, p, gate)
    err = torch.cat([x-y-d for x,y,d in zip(pp,rr,(df,dp))], 1).abs().amax(1)
    check(err.max() < 2.e-6, "Double-centering identity failed")
    norm = lambda x:x.norm(dim=1)
    nr, npair = norm(row), norm(pair)
    ok = (nr > EPS) & (npair > EPS)
    equal = torch.where(ok[:, None], pair*(nr/npair.clamp_min(EPS))[:, None], row)
    check(torch.allclose(norm(equal), nr, atol=2.e-6, rtol=2.e-6), "Write norm mismatch")
    writes = dict(row=row, pair=pair, flow=res.project(pp[0],rr[1]),
                  packet=res.project(rr[0],pp[1]), equal=equal, off=torch.zeros_like(row))
    for mode in ARMS:
        key = mode.lower()
        writes["flat_"+key] = res(f, p, torch.full_like(gate, .5), mode)
        writes["single_"+key] = res(f, single, gate, mode)
        writes["roll_"+key] = res(f, roll, gate, mode)
        ij = res(f, pd, gate, mode)
        writes["donor_"+key] = ij
        writes["add_"+key] = ij+(res(fd, p, gate, mode)-res(fd, pd, gate, mode))
    score = torch.stack([head.classify(z+writes[k]) for k in VIEWS], 1)
    stats = torch.stack((tf,tp,norm(df),norm(dp),nr,npair,F.cosine_similarity(row,pair,dim=1),
                         norm(pair-row),norm(single-p),norm(roll-p),err),1)
    return dict(scores=score.cpu().numpy(), stats=stats.cpu().numpy())


@torch.no_grad()
def replay(net, val, table, ref, device, work, token, stop):
    frozen(net, ref)
    encoded, scores = [], []
    for first in range(0, val.size, EVAL):
        stop()
        args, _ = val.batch(range(first, min(val.size, first+EVAL)), device)
        parts, native = ordered_inputs(net, args)
        encoded.append(parts)
        scores.append(native)
    inputs = [torch.cat(parts) for parts in zip(*encoded)]
    base = torch.cat(scores)
    donors = torch.as_tensor(table[:, -2].copy(), dtype=torch.long, device=device)
    chunks = []
    for first in range(0, val.size, EVAL):
        stop()
        end = min(first+EVAL, val.size)
        sl = slice(first, end)
        def compute():
            return intervene(net.fusion, [v[sl] for v in inputs], [v[donors[sl]] for v in inputs[:2]])
        key = sha(dump([token, ref, first, end]))
        batch = block(work/f"{first:06d}.block", key, compute)
        idx = VIEWS.index(net.fusion.arm.lower())
        check(np.allclose(batch["scores"][:,idx], base[sl].cpu().numpy(), atol=1.e-5, rtol=1.e-5)
              and np.array_equal(batch["scores"][:,idx].argmax(1), base[sl].argmax(1).cpu().numpy()),
              "Replay differs from original forward")
        chunks.append(batch)
    frozen(net, ref)
    return {k:np.concatenate([item[k] for item in chunks]) for k in ("scores", "stats")}
