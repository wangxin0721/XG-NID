"""Recipient-specific messages. Only the additive slots, never H1/H2, enter the reducer."""
from typing import NamedTuple

import torch
from torch import nn

from .model import FLOW_TO_PACKET, PACKET_TO_PACKET
from .flow_structure import MINIMAL
from .ordered_transition_readout import attach_continuity
from .packet_pooling import ordered_mean_pool


def require(condition, why):
    if not condition:
        raise ValueError(why)


class Local(NamedTuple):
    x: torch.Tensor             # 3 lengths, nonempty, 16 bins of observed content
    owner: torch.Tensor
    d: torch.Tensor
    ip: torch.Tensor
    raw: torch.Tensor           # [graphs, direction, count / IP bytes]
    flow: torch.Tensor          # only consulted by the extra-field ablations
    link: torch.Tensor


def aggregate(x, index, size):
    return x.new_zeros(size, x.shape[1]).index_add_(0, index, x)


def stats(ip):
    return torch.stack((torch.ones_like(ip), ip), 1)


def rebuilt(owner, d, ip, graphs):
    return aggregate(stats(ip), 2*owner+d, 2*graphs).view(-1, 2, 2)


def local_inputs(batch):
    packet, flow = batch['packet'], batch['flow'].x
    x, owner = packet.x, packet.batch
    n, g = len(owner), batch.num_graphs
    require(flow.shape == (g, 82) and torch.isfinite(flow).all() and
            torch.equal(batch['flow'].batch, torch.arange(g, device=owner.device)), 'Flow layout')
    size = torch.bincount(owner, minlength=g)
    require(len(size) == g and ((1 <= size) & (size <= 20)).all(), 'Packet support')
    edge = batch[FLOW_TO_PACKET]
    src, dst = edge.edge_index
    require(edge.edge_attr.shape == (n, 4) and len(src) == n and (dst >= 0).all()
            and (dst < n).all() and (torch.bincount(dst, minlength=n) == 1).all()
            and torch.equal(src, owner[dst]), 'Single containment required')
    a = torch.empty_like(edge.edge_attr)
    a[dst] = edge.edge_attr
    require(torch.isfinite(a).all() and (a >= 0).all() and (a == a.long()).all()
            and (a[:, 0] <= 1).all(), 'Missing or invalid contain fields')
    require(x.shape == (n, 1500) and torch.isfinite(x).all() and (x >= 0).all()
            and (x <= 255).all() and (x == x.byte()).all(), 'Invalid Packet bytes')
    direction, ip, _, declared = a.long().T
    length = declared.clamp_max(1500)
    observed = torch.arange(1500, device=x.device)[None, :] < length[:, None]
    require(not ((x != 0) & ~observed).any(), 'Nonzero padding')
    hist = torch.zeros((n, 16), dtype=torch.float32, device=x.device)
    hist.scatter_add_(1, x.long() >> 4, observed.float())
    hist = hist / length.clamp_min(1)[:, None]
    features = torch.cat((a[:, 1:].float().log1p()/10, (length > 0)[:, None].float(), hist), 1)
    raw = flow[:, list(MINIMAL)].reshape(g, 2, 2)
    check = rebuilt(owner, direction, ip, g)
    require((raw == check).all(), 'Additive Flow fields disagree with Packet reconstruction')
    links = batch[PACKET_TO_PACKET].edge_index
    i, j = links
    require(((i-j).abs() == 1).all() and torch.equal(owner[i], owner[j])
            and len(i) == 2*(n-g), 'Expected adjacent Packet links')
    expected = torch.arange(n, device=x.device)
    for step in (-1, 1):
        other = (expected+step).clamp(0, n-1)
        valid = (owner == owner[other]) & (expected != other)
        require(torch.equal(torch.bincount(i[j-i == step], minlength=n), valid.long()),
                'Missing or duplicated Packet link')
    return Local(features, owner, direction, ip, raw.long(), flow, links)


class Slots(NamedTuple):
    learned: torch.Tensor       # [packets, same/opposite or global/empty, 16]
    counts: torch.Tensor        # [packets, slots, 2], exact integers


def reduce_slots(t, u, *, directed=True, remove_u=True, remove_raw=True,
                 adjacent=False, reconstruct=False):
    g, d = t.owner, t.d
    z, b = u.double(), stats(t.ip)
    if adjacent:
        src, dst = t.link
        k = 2*dst + (d[src] != d[dst]).long()
        return Slots(aggregate(z[src], k, 2*len(d)).view(-1, 2, z.size(1)),
                     aggregate(b[src], k, 2*len(d)).view(-1, 2, 2))
    raw = rebuilt(g, d, t.ip, len(t.flow)) if reconstruct else t.raw
    if directed:
        take = torch.stack((2*g+d, 2*g+1-d), 1)
        values = aggregate(z, 2*g+d, 2*len(raw))[take]
        counts = raw.view(-1, 2)[take]
    else:
        total = aggregate(z, g, len(raw))[g]
        values = torch.stack((total, torch.zeros_like(total)), 1)
        counts = torch.stack((raw.sum(1)[g], torch.zeros_like(b)), 1)
    if remove_u:
        values = torch.stack((values[:, 0]-z, values[:, 1]), 1)
    if remove_raw:
        counts = torch.stack((counts[:, 0]-b, counts[:, 1]), 1)
    return Slots(values, counts)


def extras(t):
    """Return availability separately. No interpretation of unknown codes as a protocol."""
    p = t.flow[:, 77:82]
    binary = ((p == 0) | (p == 1)).all(1)
    known = binary & (p.sum(1) == 1)
    protocol = torch.where(known[:, None], p, 0.).float()
    flags = t.flow[:, [30, 34, 38, 42]].reshape(-1, 2, 2)
    count = t.raw[:, :, 0]
    legal = ((flags >= 0) & (flags == flags.long()) & (flags <= count[:, :, None])).all(2)
    valid = legal & (count > 0) & (protocol[:, 2:3] == 1)
    rates = torch.where(valid[:, :, None], flags / count.clamp_min(1)[:, :, None], 0.).float()
    return protocol, valid, rates, legal


MODES = ('Z1', 'local', 'Z2', 'Z3', 'Z4', 'Z5', 'direction_full', 'direction_u',
         'direction_raw', 'no_raw', 'no_u', 'adjacent', 'additive', 'rebuild',
         'protocol', 'opposite', 'extra')


class DirectionalLOO(nn.Module):
    """The nonzero version is a fixed diagnostic probe, never an updated checkpoint."""
    def __init__(self, zero=True, seed=42):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
            self.sender = nn.Linear(20, 16)
            self.query = nn.Linear(21, 16)
            self.context = nn.Linear(18, 16, bias=False)
            self.output = nn.Linear(16, 64, bias=False)
        if zero:
            nn.init.zeros_(self.output.weight)

    def condition(self, slots):
        u, b = slots
        scale = b.new_tensor([4, 12]).float()
        v = torch.cat((u.float()/4, b.float().log1p()/scale), 2)
        a, c = self.context(v).tanh().unbind(1)
        return a + c.roll(8, 1)

    def query_value(self, t, edge_only=False):
        x = t.x
        if edge_only:
            x = torch.cat((x[:, :4], torch.zeros_like(x[:, 4:])), 1)
        return self.query(torch.cat((x, t.d[:, None].float()), 1)).tanh()

    def write(self, q, h, t, additive=False):
        exists = t.raw[:, :, 0].sum(1)[t.owner] > 1
        value = self.output(q+h if additive else q*(1+h))
        return torch.where(exists[:, None], value, 0.)

    def forward(self, t, mode='Z5', *, grouping=None):
        require(mode in MODES, 'Unknown registered message')
        # Only the reduction uses the alternative partition. In particular,
        # the query always sees the recipient's true communication direction.
        reduction = t
        if grouping is not None:
            require(mode == 'direction_full', 'Only inclusive directional grouping may be permuted')
            reduction = t._replace(d=grouping[0], raw=grouping[1])
        q = self.query_value(t, mode == 'Z1')
        h = torch.zeros_like(q)
        if mode not in ('Z1', 'local'):
            u = self.sender(t.x).tanh()
            slots = reduce_slots(reduction, u, directed=mode not in ('Z2', 'Z3', 'Z4'),
                                 remove_u=mode not in ('Z2', 'direction_full', 'direction_raw'),
                                 remove_raw=mode not in ('Z2', 'Z3', 'direction_full', 'direction_u'),
                                 adjacent=mode == 'adjacent', reconstruct=mode == 'rebuild')
            if mode == 'no_raw':
                slots = slots._replace(counts=torch.zeros_like(slots.counts))
            if mode == 'no_u':
                slots = slots._replace(learned=torch.zeros_like(slots.learned))
            h = self.condition(slots)
            if mode in ('protocol', 'opposite', 'extra'):
                p, valid, rates, _ = extras(t)
                k = (t.owner, 1-t.d)
                offset = torch.zeros_like(h)
                if mode != 'opposite':
                    offset[:, :5] = p[t.owner]
                if mode != 'protocol':
                    offset[:, 5:7] = rates[k]
                    offset[:, 7] = valid[k].float()
                h = h + offset
        return self.write(q, h, t, mode == 'additive')


class Nodes(NamedTuple):
    flow: torch.Tensor
    first: torch.Tensor
    h2: torch.Tensor


class Readout(NamedTuple):
    nodes: torch.Tensor
    edges: torch.Tensor
    edge_value: torch.Tensor
    context: torch.Tensor
    mean: torch.Tensor
    residual: torch.Tensor
    logits: torch.Tensor


def encode_original(base, batch, cut=False):
    """Rebuild the historical frozen trunk explicitly. Never hook/detach the new path."""
    from torch_geometric.nn import global_mean_pool
    require(not any(m.training for m in base.modules()), 'Expected eval BN')
    pe = base.packet_encoder
    flow = global_mean_pool(base.flow_encoder(batch)['flow'], batch['flow'].batch, size=batch.num_graphs)
    index, attr = pe._edge_index_dict(batch), pe._edge_attr_dict(batch)
    node = {k: batch[k].x.float() for k in ('packet', 'flow')}
    outputs = []
    for conv, bn, relu in ((pe.convs1, pe.bns1, pe.relus1), (pe.convs2, pe.bns2, pe.relus2)):
        if cut:
            link = PACKET_TO_PACKET
            only = conv.convs[link](node['packet'], index[link], edge_attr=attr[link])
            node = {'packet': relu['packet'](bn['packet'](only/2))}
        else:
            node = pe._apply_nodewise_ops(conv(node, index, edge_attr_dict=attr), bn, relu)
        outputs.append(node['packet'])
    first = ordered_mean_pool(outputs[0], batch['packet'].batch, batch.num_graphs)
    return Nodes(flow, first, outputs[1])


def through_ordered(base, head, trunk, t, edges, message=None):
    """Inject into the last Packet node state *before* either consumer of H2."""
    src, dst, metadata, lengths = edges
    h2 = trunk.h2 if message is None else trunk.h2 + message
    mean = ordered_mean_pool(h2, t.owner, len(lengths))
    pool, _ = base.packet_pool(trunk.flow, h2, t.owner, len(lengths))
    packet = base.cross_layer(torch.cat((trunk.first, pool), 1))
    transitions = attach_continuity(torch.cat((h2[dst]-h2[src], metadata), 1), src, dst, lengths)
    # Observe the actual pre-GELU values in the readout without replacing their gradients.
    values = {}
    hooks = []
    try:
        for k in ('edge', 'context'):
            hooks.append(getattr(head.readout, k).register_forward_hook(
                lambda module, args, out, name=k: values.update({name: out})))
        residual = head.readout(mean, transitions, lengths)[0]
    finally:
        for hook in hooks:
            hook.remove()
    empty = h2.new_empty(0, 16)
    values = [torch.nn.functional.gelu(values.get(k, empty)) for k in ('edge', 'context')]
    scores = head.fusion(trunk.flow, packet + residual)[0]
    return Readout(h2, transitions, *values, mean, residual, scores)
