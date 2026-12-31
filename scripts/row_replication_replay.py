"""Reuse the existing four heads unchanged. Archive fixed-weight interventions."""
import numpy as np
import torch

from directional_cf_inputs import frozen
from directional_cf_report import pack, unpack
from directional_joint_report import sha
from directional_joint_train import digest
from dpti_replay import check
import paired_fusion_replay as original
from xgnid.paired_fusion import ARMS as EXISTING

ARMS = {k:EXISTING[k] for k in ("M2","Add","Row","Pair")}
SEEDS = (42,43,44)
TAGS = ("last","best")
PAIRS = (("Row","Add"),("Row","M2"),("Row","Pair"),("Add","M2"),("Pair","M2"))
BASE = ("ii","off","ij","ji","jj","additive")
VIEWS = dict(M2=("ii",), Add=BASE, Row=BASE+("Pair",), Pair=BASE+("Row",))
PARTS = {(tag,k):[f"frozen/{tag}_{k}_{i}.npz" for i in range(1 if k=="M2" else 4)]
         for tag in TAGS for k in ARMS}
NORM = ("write","four_corner","sum_four_norms")


@torch.no_grad()
def compare(head, inputs, donor, *, view_names=VIEWS):
    f, p, gate, z = inputs
    fd, pd = donor
    mode = head.arm
    if mode == "M2":
        return head.classify(z)[:,None,:], z.new_zeros((len(z),3))
    def write(x, y):
        return head.residual(x, y, gate, mode)
    ii, ij, ji, jj = write(f,p), write(f,pd), write(fd,p), write(fd,pd)
    additive = ij+(ji-jj)
    views = [ii, torch.zeros_like(ii), ij, ji, jj, additive]
    if len(view_names[mode]) > len(BASE):
        views.append(head.residual(f, p, gate, view_names[mode][-1]))
    norms = torch.stack((ii.norm(dim=1), (ii-additive).norm(dim=1),
                         sum(x.norm(dim=1) for x in (ii,ij,ji,jj))), 1)
    return torch.stack([head.classify(z+x) for x in views], 1), norms


@torch.no_grad()
def export(race, fresh, refs, table, *, parts=PARTS, view_names=VIEWS, compare_fn=compare):
    """Keep frozen evidence separate from the optimizer, and never retain donor representations."""
    device = race.device
    donor = torch.as_tensor(table[:,-2].copy(), device=device, dtype=torch.long)
    files = {}
    for (tag,k), paths in parts.items():
        race.stop()
        ref = refs[k][tag]
        obj = torch.load(race.work/"models"/k/(tag+".pt"), map_location="cpu", weights_only=True)
        check(obj["binding"]==race.binding and obj["epoch"]==ref["epoch"] and obj["arm"]==k
              and digest(obj["state"])==ref["state_sha256"], "Wrong frozen endpoint")
        net = race.model_factory(k, race.seed_value)
        net.load_state_dict(obj["state"], strict=True)
        net.requires_grad_(False).eval().to(device)
        frozen(net, ref)
        inputs, native = original.encoded(net, fresh, device, race.stop)
        chunks = []
        # Align the matrix shapes exactly with the original forward, including the tail.
        for start in range(0, fresh.size, original.EVAL):
            race.stop()
            sl = slice(start, start+original.EVAL)
            scores, norm = compare_fn(net.fusion, [x[sl] for x in inputs], [x[donor[sl]] for x in inputs[:2]],
                                      view_names=view_names)
            check(torch.equal(native[sl],scores[:,0]) and torch.isfinite(scores).all()
                  and torch.isfinite(norm).all(), "Frozen native scores or intervention drift")
            chunks.append((scores.cpu(),norm.cpu()))
        frozen(net, ref)
        s, d = (torch.cat(column).numpy() for column in zip(*chunks))
        check(sha(s[:,0].argmax(1).astype("u1").tobytes())==ref["predictions_sha256"], "Frozen trace")
        for path, ids in zip(paths, np.array_split(np.arange(fresh.size),len(paths))):
            files[path] = pack(dict(scores=s[ids],norm=d[ids]))
    return files


def read(files, tag, k, rows, table, native, expected_nll, *, parts=PARTS, view_names=VIEWS):
    paths = parts[tag,k]
    parts = [unpack(files[name]) for name in paths]
    for ids, part in zip(np.array_split(np.arange(len(rows)),len(paths)),parts):
        check(set(part)=={"scores","norm"} and part["scores"].shape==(len(ids),len(view_names[k]),8)
              and part["norm"].shape==(len(ids),3)
              and all(v.dtype==np.float32 and np.isfinite(v).all() for v in part.values()),
              "Frozen evidence schema")
    scores, norms = (np.concatenate([p[key] for p in parts]).astype(float) for key in ("scores","norm"))
    pred = scores.argmax(2)
    lp = scores[np.arange(len(rows)),:,rows[:,0]]
    check(np.all(scores<=0) and np.allclose(np.exp(scores).sum(2),1,rtol=0,atol=1.e-6)
          and (norms>=0).all() and np.array_equal(native,pred[:,0])
          and abs(lp[:,0].mean()+expected_nll)<=1.e-5, "Frozen raw validation drift")
    if len(view_names[k]) == 1:
        check(not norms.any(),"Bypass changed")
    else:
        self_match = table[:,-2]==np.arange(len(rows))
        check(not norms[self_match,1].any() and np.all(scores[self_match,2:6]==scores[self_match,:1])
              and np.all(norms[:,:2]<=norms[:,2:]+1.e-5*(1+norms[:,2:])), "Impossible four-corner norm")
        for idx, name in enumerate(view_names[k]):
            if name in ("pair_ij", "pair_ji", "pair_jj"):
                check(np.array_equal(scores[self_match,idx], scores[self_match,0]),
                      "Fixed-Add self match drift")
        if k=="Add":
            check(np.all(norms[:,1]<=1.e-4*(1+norms[:,0])), "Add must be separable")
    return pred, lp, norms, np.abs(np.exp(scores)-np.exp(scores[:,:1])).max(2)
