"""Fixed-receiver interventions on the trained directional message path."""
from typing import NamedTuple

import torch

from .directional_loo import (Slots, aggregate, encode_original, rebuilt, reduce_slots,
                              require, stats, through_ordered)
from .directional_joint import ARMS

NATIVE = {"M2": "G00", "M3": "G11", "M4": "D00", "M5": "D11"}
PRIMARY = {"M2": (), "M3": ("G00",), "M4": ("G00",), "M5": ("D00", "G11")}
GRID = tuple(d+flags for d in ("G", "D") for flags in ("00", "10", "01", "11"))
MODES = GRID + ("off", "local", "adjacent", "far", "unroll")
DRAWS = 8
EPS = 1e-7


def scenarios(arm):
    return MODES + tuple(path+other for other in PRIMARY[arm] for path in ("pool_", "ordered_"))


def with_receiver(slots, local, value):
    """Restore the actual recipient once, including for an inclusive mismatched reference."""
    learned, raw = slots
    return Slots(torch.stack((learned[:, 0]+value.double(), learned[:, 1]), 1),
                 torch.stack((raw[:, 0]+stats(local.ip), raw[:, 1]), 1))


def neighborhood(local, value, mode):
    slots = reduce_slots(local, value, adjacent=True)
    if mode.startswith("G"):
        slots = Slots(*(torch.stack((x.sum(1), torch.zeros_like(x[:, 1])), 1) for x in slots))
    if mode.endswith("00"):
        slots = with_receiver(slots, local, value)
    return slots


def swap_remote(local, sizes):
    """Swap the fifth position with the first later opposite one. Fix the query separately."""
    start = sizes.cumsum(0)-sizes
    ids = torch.arange(len(local.d), device=sizes.device)
    fifth = start+4
    target = local.d[fifth.clamp_max(len(ids)-1)]
    mask = (ids > fifth[local.owner]) & (local.d != target[local.owner])
    other = torch.full_like(start, len(ids))
    other.scatter_reduce_(0, local.owner[mask], ids[mask], reduce="amin")
    support = other < len(ids)
    d = local.d.clone()
    a, b = fifth[support], other[support]
    d[a], d[b] = local.d[b], local.d[a]
    raw = rebuilt(local.owner, d, local.ip, len(sizes))
    require(torch.equal(raw[:, :, 0], local.raw[:, :, 0]) and
            torch.equal(raw.sum(1), local.raw.sum(1)), "Direction swap changed totals")
    front = (ids-start[local.owner] < 3) & support[local.owner]
    return local._replace(d=d, raw=raw), support, front


def slot_diagnostics(block, slots, owner, graphs, directed):
    """Per-flow counts and sum of cancellation coefficients for active slot pairs."""
    learned, raw = slots
    scale = learned.new_tensor([4, 12]).float()
    x = torch.cat((learned.float()/4, raw.float().log1p()/scale), 2)
    activated = block.context(x).tanh()
    a, b = activated.unbind(1)
    b = b.roll(8, 1)
    # Inclusive singletons are bypassed before injection, so count no active slots there.
    eligible = torch.bincount(owner, minlength=graphs)[owner] > 1
    valid = (raw[:, :, 0] > 0) & eligible[:, None]
    both = valid.all(1)
    norm = a.norm(dim=1)+b.norm(dim=1)
    usable = both & (norm > 0)
    cancel = torch.where(usable, 1-(a+b).norm(dim=1)/norm.clamp_min(1e-30), 0.)
    require(directed or not both.any(), "Unexpected second global slot")
    high = ((activated.abs() > .95) & valid[:, :, None]).sum((1, 2))
    counts = torch.stack((valid.sum(1)*a.size(1), high,
                          both.long(), usable.long()), 1)
    return aggregate(counts, owner, graphs), aggregate(cancel.double()[:, None], owner, graphs)[:, 0]


def messages(block, local, arm, sizes):
    """Global/relative grouping and both exclusion switches share every parameter."""
    native = NATIVE[arm]
    directed = native[0] == "D"
    v = block.sender(local.x).tanh()
    q = block.query_value(local)
    def write(slots):
        return block.write(q, block.condition(slots), local)

    result = {}
    for key in GRID:
        slots = reduce_slots(local, v, directed=key[0] == "D",
                             remove_u=key[1] == "1", remove_raw=key[2] == "1")
        result[key] = write(slots)
        if key == native:
            original = slots
    actual = result[native]
    require(torch.equal(actual, block(local, ARMS[arm])), "Native message diverged")
    require(torch.equal(local.raw, rebuilt(local.owner, local.d, local.ip, len(sizes))),
            "Flow/Packet additive disagreement")
    one_way = (local.raw[:, :, 0] == 0).any(1)[local.owner]
    for suffix in ("00", "10", "01", "11"):
        require(torch.equal(result["G"+suffix][one_way], result["D"+suffix][one_way]),
                "Unidirectional equivalence")
    result["off"] = torch.zeros_like(actual)
    result["local"] = block.write(q, torch.zeros_like(q), local)
    result["adjacent"] = write(neighborhood(local, v, native))
    two = sizes[local.owner] == 2
    require(torch.allclose(actual[two], result["adjacent"][two], atol=1e-7, rtol=0),
            "Matched two-packet adjacency")
    alt, eligible, front = swap_remote(local, sizes)
    loo = native.endswith("11")
    changed = write(reduce_slots(alt, v, directed=directed, remove_u=loo, remove_raw=loo))
    result["far"] = torch.where(front[:, None], changed, actual)
    if not directed:
        require(torch.equal(result["far"], actual), "Global direction-swap null")
    # Undo the fixed coordinate rotation while keeping the two nonlinear slots.
    zeros = Slots(*(torch.stack((x[:, 0], torch.zeros_like(x[:, 0])), 1) for x in original))
    h0 = block.condition(zeros)
    other = Slots(*(torch.stack((x[:, 1], torch.zeros_like(x[:, 1])), 1) for x in original))
    result["unroll"] = block.write(q, h0+block.condition(other), local)
    single = sizes[local.owner] == 1
    require(all(not x[single].count_nonzero() for x in result.values()), "Single-packet bypass")
    counts, cancel = slot_diagnostics(block, original, local.owner, len(sizes), directed)
    return result, eligible, counts, cancel


def donor_message(block, local, mode, donor_x, donor_ip):
    """Keep receiver-specific q and d. Donor and recipient have the same direction sequence."""
    donor = local._replace(x=donor_x, ip=donor_ip,
                           raw=rebuilt(local.owner, local.d, donor_ip, len(local.flow)))
    slots = reduce_slots(donor, block.sender(donor.x).tanh(), directed=mode[0] == "D")
    if mode.endswith("00"):
        slots = with_receiver(slots, local, block.sender(local.x).tanh())
    return block.write(block.query_value(local), block.condition(slots), local)


class Paths(NamedTuple):
    packet: torch.Tensor
    ordered: torch.Tensor


def consumers(model, trunk, local, output):
    pool, _ = model.packet_pool(trunk.flow, output.nodes, local.owner, len(local.flow))
    packet = model.cross_layer(torch.cat((trunk.first, pool), 1))
    return Paths(packet, output.residual)


def flow_peak(delta, owner, size):
    out = delta.new_zeros(size)
    return out.scatter_reduce_(0, owner, delta.abs().amax(1), reduce="amax")


@torch.no_grad()
def intervene(model, arm, args, y, donor_iterator):
    """Run all replacements against one immutable trunk, returning CPU evidence only."""
    require(not any(m.training for m in model.modules()) and model.mode == ARMS[arm]
            and all(not p.requires_grad and p.grad is None for p in model.parameters()), "Unfrozen arm")
    batch, local, edges = args
    n = batch.num_graphs
    sizes = batch["packet"].ptr.diff()
    trunk = encode_original(model, batch)
    msg, support, slots, cancel = messages(model.message, local, arm, sizes)
    native = NATIVE[arm]

    def run(message):
        return through_ordered(model, model, trunk, local, edges, message)

    actual = run(msg[native])
    base = actual.logits.exp()
    paths = consumers(model, trunk, local, actual)
    scores, delta = {}, {}
    for key in MODES:
        value = actual if key == native else run(msg[key])
        scores[key] = value.logits
        delta[key] = flow_peak(msg[key]-msg[native], local.owner, n)
        if key in PRIMARY[arm]:
            alternate = consumers(model, trunk, local, value)
            scores["pool_"+key] = model.fusion(trunk.flow, alternate.packet+paths.ordered)[0]
            scores["ordered_"+key] = model.fusion(trunk.flow, paths.packet+alternate.ordered)[0]
        if key == "far":
            # Only a genuine first pair beginning at Packet 0 counts.
            left = torch.where(value.edges[:, 70].bool())[0]
            src = edges[0][left]
            first = src == batch["packet"].ptr[local.owner[src]]
            owners = local.owner[src[first]]
            pair = flow_peak((value.context-actual.context)[first], owners, n)
            pair_valid = torch.bincount(owners, minlength=n).bool() & support
    order = scenarios(arm)
    z = torch.stack([scores[k] for k in order], 1)
    require(torch.isfinite(z).all(), "Nonfinite scores")
    donors = []
    for dx, dip, valid in donor_iterator:
        candidate = donor_message(model.message, local, native, dx, dip)
        donor_scores = run(candidate).logits.exp()
        donors.append(torch.where(valid[:, None], donor_scores, torch.zeros_like(donor_scores)))
    require(len(donors) == DRAWS, "Donor draw count")
    fields = dict(pred=z.argmax(2).byte(), nll=-z.gather(2, y[:, None, None].expand(-1, len(order), 1))[:, :, 0],
                  dp=(z.exp()-base[:, None]).abs().amax(2), dm=torch.stack([delta[k] for k in MODES], 1),
                  native=base, local=scores["local"].exp(), donors=torch.stack(donors, 1),
                  far=support, valid_pair=pair_valid, pair=pair, slot_counts=slots, cancellation=cancel)
    return {k: x.cpu().numpy() for k, x in fields.items()}
