"""Endpoint diagnostics with the same trunk, native weights, and frozen BN."""
import hashlib

import numpy as np
import torch

from directional_joint_train import digest, EVAL
from dpti_replay import check
from xgnid.directional_loo import encode_original, through_ordered
from xgnid.evidence_scales import EPS
from xgnid.scales_joint import ARMS, DEPTH, ScaleOrdered, windows, write

SEEDS = (42,43,44)
TAGS = ("best","last")
PAIRS = (("S2","S1"),("S2","U2"),("S2","M2"),("S3","S2"),
         ("S3","M2"),("U2","S1"),("S1","M2"),("U2","M2"))
EXTRA = ("no_L","no_P","no_mixed","norm_U","donor","swap")
VIEWS = dict(U2=("U2","S1","S2"), S1=("S1","M2"),
             S2=("S2","S1","U2")+EXTRA, S3=("S3","S2","U_top")+EXTRA+("U3","x10"))
FIELDS = ("pred","nll","prob_change","change","peak")
PEAKS = ("M2","L","P","ordinary_L","ordinary_P","unmatched_norm")


def flow_peak(values, lengths):
    return torch.segment_reduce(values.flatten(1).abs().amax(1), "max", lengths=lengths)


def alternatives(net, t, arm, donor, swap):
    """Only change the registered blocks, without replacing the M2 path."""
    k = DEPTH[arm]
    w = windows(net.message.query,t,k)
    native = w.u if arm=="U2" else w.j
    top, u = native[:,:,k-1], w.u[:,:,k-1]
    outputs = {arm:write(native), VIEWS[arm][1]:write(native[:,:,:k-1])}
    unmatched = torch.zeros(len(top),dtype=torch.bool,device=top.device)
    if arm=="U2":
        outputs["S2"] = write(w.j)
    if arm in ("S2","S3"):
        def replace(last):
            return write(torch.cat((native[:,:,:-1],last[:,:,None]),2))
        outputs[VIEWS[arm][2]] = replace(u)
        outputs["no_L"] = replace(torch.stack((top[:,0]*0,top[:,1]),1))
        outputs["no_P"] = replace(torch.stack((top[:,0],top[:,1]*0),1))
        only = top[:,1].masked_fill(w.mixed[:,k-1,None],0.)
        outputs["no_mixed"] = replace(torch.stack((top[:,0],only),1))
        norm = u.norm(dim=-1,keepdim=True)
        target = top.norm(dim=-1,keepdim=True)
        unmatched = ((norm==0)&(target>0)).flatten(1).any(1)
        aligned = torch.where(norm>0,u*(target/norm.clamp_min(1e-100)),top)
        check(torch.allclose(aligned.norm(dim=-1,keepdim=True),target,rtol=1e-9,atol=1e-10),
              "Bad norm match")
        outputs["norm_U"] = replace(aligned)
        for key, hist in (("donor",donor),("swap",swap)):
            z = windows(net.message.query,t,k,hist=hist).j[:,1,-1]
            outputs[key] = replace(torch.stack((top[:,0],z),1))
        if arm=="S3":
            outputs["U3"] = write(w.u)
            outputs["x10"] = replace(10*top)
    check(tuple(outputs)==VIEWS[arm],"Wrong replay order")
    return outputs, top.float(), u.float(), unmatched


@torch.no_grad()
def frozen(race, fresh, refs, plan):
    result = {}
    offsets = np.r_[0,fresh.v["n"].numpy().cumsum()]
    hist = fresh.v["x"][:,4:]
    for tag in TAGS:
        for arm, views in VIEWS.items():
            race.stop()
            obj = torch.load(race.work/"models"/arm/(tag+".pt"), map_location="cpu",weights_only=True)
            ref = refs[arm][tag]
            check(obj["arm"]==arm and obj["epoch"]==ref["epoch"] and obj["binding"]==race.binding
                  and digest(obj["state"])==ref["state_sha256"],"Wrong frozen endpoint")
            net = ScaleOrdered(arm,race.seed_value)
            net.load_state_dict(obj["state"],strict=True)
            net.requires_grad_(False).eval().to(race.device)
            chunks = []
            for start in range(0,fresh.size,EVAL):
                race.stop()
                end = min(fresh.size,start+EVAL)
                (graph,t,edges),y = fresh.batch(range(start,end),race.device)
                trunk = encode_original(net,graph)
                base = net.message(t,"Z2")
                sl = slice(offsets[start],offsets[end])
                def selected(index):
                    return hist[torch.from_numpy(index[sl])].to(race.device)
                writes, top, u, skip = alternatives(net,t,arm,selected(plan.donor),selected(plan.swap))
                sizes = graph["packet"].ptr.diff()
                peaks = [flow_peak(z,sizes) for z in
                         (base,top[:,0],top[:,1],u[:,0],u[:,1],skip[:,None].float())]
                native = base+writes[arm]
                check(torch.equal(native,net.add_scales(base,t)), "Native scale mismatch")
                scores, changes = [], []
                for view in views:
                    msg = base+writes[view]
                    if view!=arm:
                        changes.append(flow_peak(native-msg,sizes))
                    scores.append(through_ordered(net,net,trunk,t,edges,msg).logits)
                z = torch.stack(scores,1)
                dp = (z[:,1:].exp()-z[:,:1].exp()).abs().amax(2)
                nll = -z.gather(2,y[:,None,None].expand(-1,len(views),1)).squeeze(-1)
                check(torch.isfinite(z).all(), "Nonfinite scores")
                chunks.append((z.argmax(2).byte().cpu(),nll.cpu(),dp.cpu(),torch.stack(changes,1).cpu(),
                               torch.stack(peaks,1).cpu()))
            check(digest(net.state_dict())==ref["state_sha256"] and not any(m.training for m in net.modules())
                  and all(p.grad is None and not p.requires_grad for p in net.parameters()), "Frozen model drift")
            values = {k:torch.cat(items).numpy() for k,items in zip(FIELDS,zip(*chunks))}
            check(hashlib.sha256(values["pred"][:,0].tobytes()).hexdigest()==ref["predictions_sha256"]
                  and abs(values["nll"][:,0].mean(dtype=float)-ref["nll"])<=1e-5,
                  "Native replay disagreement")
            result[tag,arm] = values
    return result
