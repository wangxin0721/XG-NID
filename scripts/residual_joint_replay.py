"""Fixed structural denominators, then paired, weight-frozen validation interventions."""
import hashlib

import numpy as np
import torch

from directional_cf_report import pack
from directional_joint_train import digest, EVAL
from dpti_replay import check
from xgnid.directional_loo import encode_original, through_ordered
from xgnid.directional_residual import margins, remaining, weights
from xgnid.residual_joint import ARMS, ResidualOrdered

SEEDS = (42, 43, 44)
TAGS = ("best", "last")
PAIRS = (("B", "M2"), ("B", "A"), ("B", "O"), ("B", "F"),
         ("A", "M2"), ("O", "M2"), ("F", "M2"), ("B10", "B"), ("B10", "M2"))
VIEWS = dict(A=("A", "M2"), O=("O", "M2"), F=("F", "M2"),
             B=("B", "M2", "O", "F"), B10=("B10", "M2", "B"))
SUPPORT = ("partial_both", "A", "O", "F", "B")
FIELDS = ("pred", "nll", "prob_change", "peak")
EPS = 1e-7


def available(flags, arm):
    return flags[:, SUPPORT.index("B" if arm == "B10" else arm)].astype(bool)


@torch.no_grad()
def structure(graphs, stop):
    """No labels, logits, weights or sender values define the panel membership."""
    parts = []
    for start in range(0, graphs.size, 512):
        stop()
        (batch, t, edges), _ = graphs.batch(range(start, min(start+512, graphs.size)), "cpu")
        src, dst, _, lengths = edges
        size, g, a, d = batch.num_graphs, t.owner, t.x[:, 3].long(), t.d
        count = batch["packet"].ptr.diff()
        check(torch.equal(src, torch.where(g[1:] == g[:-1])[0]) and torch.equal(dst, src+1)
              and torch.equal(count, lengths+1), "Incomplete chronological chain")
        n, k, _, _ = margins(g, a, d, torch.zeros(len(d), 1, dtype=torch.double), size)
        freq, _ = remaining(g, d, a, src, dst, torch.zeros(len(src), 1, dtype=torch.double), size)
        _, ordinary, _, _, b = weights(n, k, d, freq)
        f = weights(n, k, d, freq, free=True)[-1]
        o = ((freq > 0) & (ordinary.abs() > 1e-12)).any(2).any(1)
        first = ((k > 0) & (k < n)).any(1)
        def any_in_flow(mask):
            return torch.bincount(g[mask], minlength=size) > 0
        both = any_in_flow(a.bool() & (d == 0)) & any_in_flow(a.bool() & (d == 1))
        mix = both & any_in_flow(a == 0)
        parts.append(torch.stack([mix, *map(any_in_flow, (first, o, f, b))], 1).byte())
    flags = torch.cat(parts).numpy()
    summary = dict(flows=len(flags), packets=int(graphs.v["n"].sum()),
                   sha256=hashlib.sha256(flags.tobytes()).hexdigest(),
                   counts=dict(zip(SUPPORT, flags.sum(0).tolist())))
    return flags, summary


def validate_flags(cfg, rows, flags):
    n, filled, dual = rows[:, 2:5].T
    check(flags.shape == (len(rows), len(SUPPORT)) and flags.dtype == np.uint8
          and flags.max() <= 1, "Structural evidence schema")
    both, first, ordinary, free, b = flags.T.astype(bool)
    check(not ((dual == 0) & flags.any(1)).any()
          and not (both & ((filled < 2) | (filled >= n))).any()
          and not (first & (n < 3)).any() and not (ordinary & (n < 4)).any()
          and not (b & ~first).any() and not ((b | free) & (n < 5)).any()
          and not ((b != free) & ((filled == 0) | (filled == n))).any(), "Impossible support")
    check(cfg["support"]["val"] == dict(flows=len(rows), packets=int(n.sum()),
          sha256=hashlib.sha256(flags.tobytes()).hexdigest(),
          counts=dict(zip(SUPPORT, flags.sum(0).tolist()))), "Unbound validation support")


def flow_peak(tensor, lengths):
    return torch.segment_reduce(tensor.abs().amax(1), "max", lengths=lengths)


@torch.no_grad()
def frozen(race, fresh, refs, flags):
    """Every column in an intervention shares the same weights and one trunk pass."""
    result = {}
    for tag in TAGS:
        for arm, views in VIEWS.items():
            race.stop()
            path = race.work/"models"/arm/(tag+".pt")
            obj = torch.load(path, map_location="cpu", weights_only=True)
            ref = refs[arm][tag]
            check(obj["arm"] == arm and obj["epoch"] == ref["epoch"] and obj["binding"] == race.binding
                  and digest(obj["state"]) == ref["state_sha256"], "Wrong frozen endpoint")
            net = ResidualOrdered(arm, race.seed_value)
            net.load_state_dict(obj["state"], strict=True)
            net.requires_grad_(False).eval().to(race.device)
            chunks = []
            for start in range(0, fresh.size, EVAL):
                race.stop()
                end = min(fresh.size, start+EVAL)
                (graph, t, edges), y = fresh.batch(range(start, end), race.device)
                trunk = encode_original(net, graph)
                base = net.message(t, "Z2")
                lengths = graph["packet"].ptr.diff()
                scores, peaks = [], [flow_peak(base, lengths)]
                for view in views:
                    msg = net.with_residual(t, edges, base, view)
                    if view != "M2":
                        null = torch.from_numpy(~available(flags[start:end], view)).to(y.device)
                        peak = flow_peak(msg-base, lengths)
                        check(not peak[null].any(), "Residual escaped support")
                        peaks.append(peak)
                    scores.append(through_ordered(net, net, trunk, t, edges, msg).logits)
                z = torch.stack(scores, 1)
                prob = z.exp()
                dp = (prob[:, 1:]-prob[:, :1]).abs().amax(2)
                nll = -z.gather(2, y[:, None, None].expand(-1, len(views), 1)).squeeze(-1)
                check(torch.isfinite(z).all(), "Nonfinite frozen score")
                chunks.append((z.argmax(2).byte().cpu(), nll.cpu(), dp.cpu(), torch.stack(peaks, 1).cpu()))
            check(digest(net.state_dict()) == ref["state_sha256"] and not any(m.training for m in net.modules())
                  and all(p.grad is None and not p.requires_grad for p in net.parameters()), "Frozen model drift")
            for key, xs in zip(FIELDS, zip(*chunks)):
                result[f"{tag}_{arm}_{key}"] = torch.cat(xs).numpy()
            check(hashlib.sha256(result[f"{tag}_{arm}_pred"][:, 0].tobytes()).hexdigest()
                  == ref["predictions_sha256"] and
                  abs(result[f"{tag}_{arm}_nll"][:, 0].mean(dtype=float)-ref["nll"]) <= 1e-5,
                  "Native replay disagreement")
    return pack(result)
