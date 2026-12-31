"""Local-state conditioning on Ordered edge values. No new observations."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

from .directional_joint import JointOrdered
from .ordered_transition_readout import attach_continuity
from .packet_pooling import ordered_mean_pool


ARMS = dict(B0="ordered", B1="state", B2="concat", B3="separate", B4="local", B6="global")
ADDED = dict(B0=0, B1=1280, B2=2304, B3=2304, B4=2304, B6=2304)


def rms(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1.e-6)


def rotate(v, condition):
    """Eight norm-preserving planar rotations of the signed component only."""
    if condition.shape != v.shape or v.shape[-1] != 16:
        raise ValueError("Expected aligned 16-channel conditions")
    a, b = condition.chunk(2, dim=-1)
    theta = (math.pi/8) * (a-b)
    c, s = theta.cos(), theta.sin()
    x, y = v.chunk(2, dim=-1)
    return torch.cat((c*x-s*y, s*x+c*y), dim=-1)


class StateWrite(nn.Module):
    def __init__(self, arm, seed=42):
        super().__init__()
        if arm not in ARMS or arm == "B0":
            raise ValueError("Unknown state arm")
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(seed+4000).get_state())
            self.state = nn.Linear(64, 16, bias=False)
            self.change = nn.Linear(64, 16, bias=False)
            self.output = nn.Linear(16, 16, bias=False)
        nn.init.zeros_(self.output.weight)

    def code(self, state):
        return self.state(rms(state)).tanh()

    def mix(self, midpoint, difference, *, condition=None):
        if condition is not None and self.arm not in ("B4", "B6"):
            raise ValueError("Angle replacement only applies to a rotation")
        p = self.state(rms(midpoint))
        u = p.tanh()
        if self.arm == "B1":
            return u
        q = self.change(rms(difference))
        if self.arm == "B2":
            # Block form of a single linear map on concatenated normalized inputs.
            return (p+q).tanh()
        v = q.tanh()
        if self.arm == "B6" and condition is None:
            raise ValueError("Missing whole-flow condition")
        if self.arm in ("B4", "B6"):
            v = rotate(v, u if condition is None else condition)
        return (u+v) / math.sqrt(2)

    def forward(self, s, d, condition=None):
        return self.output(self.mix(s, d, condition=condition))


class Encoded(NamedTuple):
    flow: torch.Tensor
    packet: torch.Tensor
    query: torch.Tensor
    steps: torch.Tensor
    lengths: torch.Tensor
    midpoint: torch.Tensor
    owner: torch.Tensor


class StateOrdered(JointOrdered):
    def __init__(self, arm, seed=42):
        super().__init__("M0", seed)
        self.message = StateWrite(arm, seed)

    def encode(self, batch, local, edges):
        size = batch.num_graphs
        flow = global_mean_pool(self.flow_encoder(batch)["flow"], batch["flow"].batch, size=size)
        h1, h2 = self.depths(self.packet_encoder, batch)
        first = ordered_mean_pool(h1, local.owner, size)
        second, _ = self.packet_pool(flow, h2, local.owner, size)
        packet = self.cross_layer(torch.cat((first, second), dim=1))
        src, dst, meta, lengths = edges
        steps = attach_continuity(torch.cat((h2[dst]-h2[src], meta), 1), src, dst, lengths)
        return Encoded(flow, packet, ordered_mean_pool(h2, local.owner, size), steps, lengths,
                       (h2[dst]+h2[src])*0.5, local.owner[src])

    def whole(self, x):
        return self.message.code(x.query[x.owner])

    def classify(self, x, *, replacement=None):
        if replacement is not None and (self.training or self.message.arm != "B4"):
            raise ValueError("Frozen B4 interventions only")
        condition = self.whole(x) if self.message.arm == "B6" else replacement
        write = self.message(x.midpoint, x.steps[:, :64], condition)
        delta, _ = self.readout(x.query, x.steps, x.lengths, value_delta=write)
        return self.fusion(x.flow, x.packet + delta)[0], write

    def forward(self, batch, local, edges):
        return self.classify(self.encode(batch, local, edges))[0]


def build_model(arm, seed=42):
    return JointOrdered("M0", seed) if arm == "B0" else StateOrdered(arm, seed)
