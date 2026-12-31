"""Paired training checks and label-blind, angle-only B4 interventions."""
import io

import numpy as np
import torch

from directional_joint_train import Race, digest, verify_paths as base_paths
from dpti_replay import check
from scales_joint_support import COLUMNS
from xgnid.state_transition import ARMS, ADDED, build_model

SEED = 42
TAGS = ("last", "best")
VIEWS = ("native", "B5", "cycle", "identity", "global")
PARTS = {tag: "replay/"+tag+".npz" for tag in TAGS}
PARAMETERS = {k: 864696 if k == "B0" else 867000 for k in ARMS}
ADAM = {k: 838520+v for k, v in ADDED.items()}
INITIAL = dict(common="c14d7d8871230597a31f5248567d71a6eb2caad3b9e7dae879fea331a2c15741",
               message="06cfca5e53b3e82c6aae12397165ecca15873390df46da5e0259b463f9d4c411",
               parameters=PARAMETERS)


def verify_paths(k, probes):
    base_paths("M0", probes)
    check(len(probes) == 3 and all(("message_paths" in x) == (k != "B0") for x in probes),
          k+" state path presence")
    if k != "B0":
        for name in ("output", "state", "change"):
            active = any(x["message_paths"][name] > 0 for x in probes)
            check(active == (name != "change" or k != "B1"), k+" unexpected gradient "+name)


def participation(net, opt):
    return sum(p.numel() for p in net.parameters() if p in opt.state)


class StateRace(Race):
    path_check = staticmethod(verify_paths)

    def step(self, k, args, y):
        super().step(k, args, y)
        if self.updates == 2:
            check(participation(self.nets[k], self.opts[k]) == ADAM[k], k+" Adam paths")


def cycle(code, lengths):
    """Next edge within each flow, wrapping only the condition, never the edge."""
    index = torch.arange(len(code), device=code.device)
    ends = lengths.cumsum(0)
    nonempty = lengths > 0
    right = index + 1
    right[ends[nonempty]-1] = (ends-lengths)[nonempty]
    return code[right]


def interventions(net, x, donors, matched):
    current = net.message.code(x.midpoint)
    check(current.shape == donors.shape and matched.shape == x.lengths.shape,
          "Misaligned donor conditions")
    # Unmatched flows must be exact self-controls even if a separate CUDA
    # encoding of their graph differs slightly in the last bits.
    donors = torch.where(matched[x.owner, None], donors, current)
    return {"native": None, "B5": donors, "cycle": cycle(current, x.lengths),
            "identity": torch.zeros_like(current), "global": net.whole(x)}


@torch.no_grad()
def replay_one(net, fresh, table, batch_size, device, stop):
    """Cache only angle inputs. Use ordinary validation batch boundaries in both passes."""
    check(not net.training and net.message.arm == "B4", "Expected frozen B4")
    donors = table[:, COLUMNS.index("donor")]
    spans = [range(i, min(i+batch_size, fresh.size)) for i in range(0, fresh.size, batch_size)]
    cache = []
    for idx in spans:
        stop()
        args, _ = fresh.batch(idx, device)
        x = net.encode(*args)
        cache.extend(net.message.code(x.midpoint).cpu().split(x.lengths.tolist()))
    scores, changes = [], []
    for idx in spans:
        stop()
        args, _ = fresh.batch(idx, device)
        x = net.encode(*args)
        swap = [cache[i] for i in donors[idx.start:idx.stop]]
        check([len(t) for t in swap] == x.lengths.tolist(), "Donor lengths")
        matched = donors[idx.start:idx.stop] != np.arange(idx.start, idx.stop)
        choices = interventions(net, x, torch.cat(swap).to(device), torch.as_tensor(matched, device=device))
        check(tuple(choices) == VIEWS, "Unexpected intervention")
        predictions, maxima = [], []
        for view, code in choices.items():
            pred, write = net.classify(x, replacement=code)
            predictions.append(pred)
            if view == "native":
                base = write
            else:
                shift = (write-base).abs().amax(1, keepdim=True)
                maxima.append(torch.segment_reduce(shift, "max", lengths=x.lengths,
                                                   axis=0, initial=0.).flatten())
        scores.append(torch.stack(predictions).cpu())
        changes.append(torch.stack(maxima).cpu())
    blob = io.BytesIO()
    np.savez_compressed(blob, scores=torch.cat(scores, 1).numpy(), shifts=torch.cat(changes, 1).numpy())
    return blob.getvalue()


def export(race, fresh, refs, table):
    files = {}
    for tag in TAGS:
        net = build_model("B4", SEED)
        path = race.work/"models"/"B4"/(tag+".pt")
        obj = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(obj["state"], strict=True)
        ref = refs["B4"][tag]
        check(obj["arm"] == "B4" and obj["binding"] == race.binding and obj["epoch"] == ref["epoch"]
              and digest(net.state_dict()) == ref["state_sha256"], "Unexpected intervention checkpoint")
        net.to(race.device).eval()
        files[PARTS[tag]] = replay_one(net, fresh, table, race.binding["eval_batch"], race.device, race.stop)
        check(digest(net.state_dict()) == ref["state_sha256"], "Frozen weights changed")
    return files
