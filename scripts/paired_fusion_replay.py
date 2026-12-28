"""Matched interventions on the new branch only, after model selection."""
import torch

from directional_joint_report import sha
from directional_joint_train import digest, EVAL
from dpti_replay import check
from xgnid.paired_fusion import ARMS, PairedOrdered, marginals

TAGS = ("last", "best")
COMMON = ("ii", "off", "ij", "ji", "jj", "additive")
VIEWS = {k: COMMON + (("Row", "Uniform") if k == "Pair" else ()) for k in ARMS if k != "M2"}
PAIRS = tuple(("Pair", k) for k in ("Row", "Add", "Uniform", "M2")) + (
    ("Add", "M2"), ("Row", "M2"), ("Uniform", "M2"))
STATS = ("message_rms", "residual_norm", "relative_norm", "tv_flow", "tv_packet",
         "four_norm", "local_logp", "relative_four")
FIELDS = ("pred", "nll", "dp", "stats")
EPS = 1.e-6


def interventions(head, inputs, donor, y):
    """All four corners have the receiver's original gate, z, label and classifier."""
    f, p, gate, z = inputs
    fd, pd = donor
    res, arm = head.residual, head.arm
    messages = res.messages(f, p, gate, arm)
    ii = res.project(*messages)
    ij = res(f, pd, gate, arm)
    ji = res(fd, p, gate, arm)
    jj = res(fd, pd, gate, arm)
    # This order also makes the self-donor additive reference exactly ii.
    reference = ij+(ji-jj)
    delta = ii-reference
    writes = dict(ii=ii, off=torch.zeros_like(ii), ij=ij, ji=ji, jj=jj, additive=reference)
    if arm == "Pair":
        for other in ("Row", "Uniform"):
            writes[other] = res(f, p, gate, other)
    check(tuple(writes) == VIEWS[arm], "Frozen view order")
    score = torch.stack([head.classify(z+x) for x in writes.values()], 1)
    # Differentiate only a disposable copy of the pre-residual input.
    with torch.enable_grad():
        base = z.detach().requires_grad_(True)
        true = head.classify(base).gather(1, y[:, None]).sum()
        direction, = torch.autograd.grad(true, base)
    local = (direction*delta).sum(1)
    a, b = marginals(gate)
    tv = [.5*(x-1./x.size(1)).abs().sum(1) for x in (a, b)]
    scale = sum(x.norm(dim=1) for x in (ii, ij, ji, jj))
    stats = torch.stack((torch.cat(messages, 1).square().mean(1).sqrt(),
                         ii.norm(dim=1), ii.norm(dim=1)/z.norm(dim=1).clamp_min(EPS),
                         *tv, delta.norm(dim=1), local, delta.norm(dim=1)/scale.clamp_min(EPS)), 1)
    return score, stats


@torch.no_grad()
def encoded(net, fresh, device, stop):
    """Read the native fusion inputs only during evaluation. Never hook the training graph."""
    chunks = []
    capture = net.fusion.register_forward_pre_hook(lambda head, args: chunks.append(head.inputs(*args)))
    try:
        native = []
        for start in range(0, fresh.size, EVAL):
            stop()
            args, _ = fresh.batch(range(start, min(fresh.size, start+EVAL)), device)
            native.append(net(*args))
        check(len(chunks) == len(native), "Unexpected fusion call count")
        return tuple(torch.cat(xs) for xs in zip(*chunks)), torch.cat(native)
    finally:
        capture.remove()


@torch.no_grad()
def frozen(race, fresh, replay, table):
    donor = torch.as_tensor(table[:, -2].copy(), dtype=torch.long, device=race.device)
    y = fresh.v["y"].to(race.device)
    results = {}
    for tag in TAGS:
        for arm in VIEWS:
            race.stop()
            obj = torch.load(race.work/"models"/arm/(tag+".pt"), map_location="cpu", weights_only=True)
            ref = replay[arm][tag]
            check(obj["arm"] == arm and obj["epoch"] == ref["epoch"] and obj["binding"] == race.binding
                  and digest(obj["state"]) == ref["state_sha256"], "Wrong frozen endpoint")
            net = PairedOrdered(arm, race.seed_value)
            net.load_state_dict(obj["state"], strict=True)
            net.requires_grad_(False).eval().to(race.device)
            inputs, native = encoded(net, fresh, race.device, race.stop)
            chunks = []
            for start in range(0, fresh.size, EVAL):
                race.stop()
                sl = slice(start, start+EVAL)
                score, stats = interventions(net.fusion, [x[sl] for x in inputs],
                                             [x[donor[sl]] for x in inputs[:2]], y[sl])
                check(torch.equal(native[sl], score[:, 0]) and torch.isfinite(score).all()
                      and torch.isfinite(stats).all(), "Native/intervention discrepancy")
                nll = -score.gather(2, y[sl, None, None].expand(-1, score.size(1), 1)).squeeze(2)
                dp = (score[:, 1:].exp()-score[:, :1].exp()).abs().amax(2)
                chunks.append((score.argmax(2).byte(), nll, dp, stats))
            values = {k: torch.cat(xs).cpu().numpy() for k, xs in zip(FIELDS, zip(*chunks))}
            check(sha(values["pred"][:, 0].tobytes()) == ref["predictions_sha256"]
                  and abs(values["nll"][:, 0].mean(dtype=float)-ref["nll"]) <= 1.e-5,
                  "Reloaded predictions drift")
            check(digest(net.state_dict()) == ref["state_sha256"] and not any(m.training for m in net.modules())
                  and all(p.grad is None and not p.requires_grad for p in net.parameters()), "Frozen model drift")
            results[tag, arm] = values
    return results
