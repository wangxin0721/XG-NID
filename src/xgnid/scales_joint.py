"""Ordered with nested, parameter-free scale writes before both H2 consumers."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .directional_joint import JointOrdered
from .directional_loo import require
from .evidence_scales import contrast, factors

ARMS = dict(M2="global", U2="ordinary_12", S1="local", S2="mixed_difference_12",
            S3="mixed_difference_123")
DEPTH = dict(M2=0, U2=2, S1=1, S2=2, S3=3)


class Windows(NamedTuple):
    j: torch.Tensor       # [packet, layout/content, order, channel]
    u: torch.Tensor
    mixed: torch.Tensor   # [packet, order]


def windows(query, t, depth, hist=None, ordinary_only=False):
    """Batched implementation of evidence_scales.intervals on preverified chains.

    Compute in float64. Mask before writing any value or passing any gradient
    across flow boundaries. The selected local factors stay in autograd.
    """
    require(1 <= depth <= 3, "Unknown depth")
    l, z = factors(query, t.x, t.d, t.x[:, 4:] if hist is None else hist)
    v = torch.stack((l, z), 1)
    g = t.owner
    present = t.x[:, 3].bool()
    filled = torch.zeros_like(g)
    positions = torch.arange(len(g), device=g.device)
    js, us, mixed, previous = [], [], [], []
    for i in range(depth):
        valid = (positions >= i) & (g == g.roll(i))
        filled = filled+present.roll(i).long()
        mixed.append(valid & (filled > 0) & (filled <= i))
        # Align each true interval at its last packet. L is always available.
        previous.insert(0, v.roll(i, 0))
        enabled = torch.stack((valid, valid & (filled > 0)), 1)[:, :, None]
        vals = torch.stack(previous, 2).reshape(-1, i+1, 8)
        # Both arms evaluate the same cube. U exposes only its two endpoints.
        pure, ordinary = contrast(vals)
        us.append(torch.where(enabled, ordinary.reshape_as(v), 0.))
        if not ordinary_only:
            js.append(torch.where(enabled, pure.reshape_as(v), 0.))
    u = torch.stack(us, 2)
    return Windows(torch.stack(js, 2) if js else None, u, torch.stack(mixed, 1))


def write(blocks):
    """Fixed L1,L2,L3,P1,P2,P3 channel slots even when a scale is absent."""
    x = F.pad(blocks, (0, 0, 0, 3-blocks.shape[2]))
    return F.pad(x.flatten(1), (0, 16)).float()


class ScaleOrdered(JointOrdered):
    def __init__(self, arm, seed=42):
        require(arm in ARMS, "Unknown scale arm")
        super().__init__("M2", seed)
        self.arm = arm
        # Derived from the common optimizer cursor in ScaleRace. Reloaded
        # best and last checkpoints are always at full strength.
        self.strength = 1.

    def packet_message(self, batch, local, edges):
        base = super().packet_message(batch, local, edges)
        return self.add_scales(base, local)

    def add_scales(self, base, local):
        if self.arm == "M2" or self.strength == 0:
            return base
        ordinary = self.arm == "U2"
        block = windows(self.message.query, local, DEPTH[self.arm], ordinary_only=ordinary)
        return base+self.strength*write(block.u if ordinary else block.j)
