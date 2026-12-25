"""Precompute the control on CPU, outside the model and the training RNG."""
import io
import hashlib

import numpy as np
import torch

from dpti_replay import check
from directional_joint_train import digest, EVAL
from xgnid.directional_joint import JointOrdered
from xgnid.directional_loo import encode_original, rebuilt, through_ordered

SEEDS = (42, 43, 44)
ARMS = dict(M0=None, M2="Z2", M4="direction_full", R="permuted_direction_full")
TAGS = ("best", "last")
SWAPS = ("M4", "R")
VIEWS = ("native", "exchange", "global")
PAIRS = (("M4", "M2"), ("M4", "R"), ("M4", "M0"), ("R", "M2"), ("M2", "M0"))
CONTROL_SEED = 2020


def attach(graphs, part):
    """No class or sample features enter the choice of the permutation."""
    domain = {"train": 0, "val": 1}[part]
    v = graphs.v
    n = v["n"]
    original = v["direction"].numpy()
    scrambled = original.copy()
    for start, size, group in zip(graphs.starts["n"].tolist(), n.tolist(), graphs.groups.tolist()):
        if size == 1:
            continue
        perm = np.random.default_rng([CONTROL_SEED, domain, group, size]).permutation(size)
        scrambled[start:start+size] = original[start+perm]
    assignment = torch.from_numpy(scrambled)
    owner = torch.arange(graphs.size).repeat_interleave(n)
    totals = rebuilt(owner, assignment, v["ip"], graphs.size)
    raw = v["raw"]
    check(torch.equal(rebuilt(owner, v["direction"], v["ip"], graphs.size), raw)
          and torch.equal(totals[:, :, 0], raw[:, :, 0])
          and torch.equal(totals.sum(1), raw.sum(1)), "Unmatched pseudo directions or IP totals")
    # Relative grouping is identical after complementing every bit of a flow.
    flips = torch.bincount(owner[assignment != v["direction"]], minlength=graphs.size)
    changed = (flips > 0) & (flips < n)
    possible = (n >= 3) & (raw[:, :, 0] > 0).all(1)
    check(not (changed & ~possible).any(), "Impossible partition change")
    flags = ((flips == n).long()+2*changed.long()).byte().numpy()
    v["random_group"], v["random_totals"] = assignment, totals
    return flags, dict(flows=graphs.size, packets=len(original), changed_bits=int(flips.sum()),
                       eligible=int(possible.sum()), identical=int((flips == 0).sum()),
                       complement=int((flips == n).sum()), changed=int(changed.sum()),
                       flags_sha256=hashlib.sha256(flags.tobytes()).hexdigest(),
                       grouping_sha256=hashlib.sha256(scrambled.astype("u1").tobytes()).hexdigest(),
                       totals_sha256=hashlib.sha256(totals.numpy().astype("<i8").tobytes()).hexdigest())


@torch.no_grad()
def cross_replay(race, fresh, refs, flags):
    """Use authentic raw validation graphs and the two already saved networks per endpoint."""
    results = {}
    for tag in TAGS:
        for arm in SWAPS:
            race.stop()
            src = race.work/"models"/arm/(tag+".pt")
            obj = torch.load(src, map_location="cpu", weights_only=True)
            ref = refs[arm][tag]
            check(obj["arm"] == arm and obj["epoch"] == ref["epoch"]
                  and obj["binding"] == race.binding and digest(obj["state"]) == ref["state_sha256"],
                  "Wrong model for cross replay")
            model = JointOrdered(arm, race.seed_value)
            model.load_state_dict(obj["state"])
            model.requires_grad_(False).eval().to(race.device)
            chunks = []
            for start in range(0, fresh.size, EVAL):
                race.stop()
                end = min(fresh.size, start+EVAL)
                args, y = fresh.batch(range(start, end), race.device)
                # Share one exact trunk. A second CUDA GAT pass could make a
                # null intervention appear active solely from reduction order.
                batch, local, edges = args
                trunk = encode_original(model, batch)
                groups = batch["packet"].random_group, batch["flow"].random_totals
                logs = []
                for view in VIEWS:
                    alternative = ((arm == "R" and view == "native") or
                                   (arm == "M4" and view == "exchange"))
                    mode = "Z2" if view == "global" else "direction_full"
                    msg = model.message(local, mode, grouping=groups if alternative else None)
                    logs.append(through_ordered(model, model, trunk, local, edges, msg).logits)
                z = torch.stack(logs, 1)
                unchanged = torch.from_numpy(flags[start:end] != 2).to(race.device)
                single_direction = (local.raw[:, :, 0] == 0).any(1)
                for column, mask in ((1, unchanged), (2, single_direction)):
                    check(torch.allclose(z[mask, 0], z[mask, column], rtol=1e-6, atol=1e-6)
                          and torch.equal(z[mask, 0].argmax(1), z[mask, column].argmax(1)),
                          "Equivalent partition changed prediction")
                check(torch.isfinite(z).all(), "Nonfinite frozen score")
                nll = -z.gather(2, y[:, None, None].expand(-1, len(VIEWS), 1)).squeeze(-1)
                chunks.append((z.argmax(2).byte().cpu(), nll.cpu()))
            check(digest(model.state_dict()) == ref["state_sha256"]
                  and all(not m.training for m in model.modules())
                  and all(p.grad is None and not p.requires_grad for p in model.parameters()),
                  "Frozen network changed")
            pred, nll = (torch.cat(xs).numpy() for xs in zip(*chunks))
            check(hashlib.sha256(pred[:, 0].tobytes()).hexdigest() == ref["predictions_sha256"]
                  and abs(nll[:, 0].mean(dtype=float)-ref["nll"]) <= 1e-5, "Native replay disagreement")
            results[tag+"_"+arm+"_pred"] = pred
            results[tag+"_"+arm+"_nll"] = nll
    out = io.BytesIO()
    np.savez_compressed(out, **results)
    return out.getvalue()
