"""Stage 23. The only change to JointOrdered is the message read by H2."""
import torch

from .directional_joint import JointOrdered
from .directional_loo import require
from .directional_residual import (edge_features, inject, margins, pool, remaining, weights)

ARMS = dict(M2="global", A="linear", O="unprojected", F="pooled_margins",
            B="stratified", B10="stratified_x10")
GAINS = dict(M2=0, A=1, O=1, F=1, B=1, B10=10)


def contrast(t, edges, u, arm):
    """Pool only the requested statistic. The local sender stays in autograd.

    Graph packing checks the complete forward chain before optimization.
    Counts, direction coefficients and availability types are graph constants.
    """
    require(arm in GAINS and arm != "M2", "Expected a residual arm")
    owner, d, size = t.owner, t.d, len(t.flow)
    a = t.x[:, 3].long()
    u = u.double()
    if arm == "A":
        return margins(owner, a, d, u, size)[2]

    src, dst = edges[:2]
    freq, sums = remaining(owner, d, a, src, dst, edge_features(u, src, dst), size)
    # The reference projection uses no learned values. Discard the count
    # channel's empty gradient path without detaching the ordered pair sums.
    with torch.no_grad():
        n, k, _, _ = margins(owner, a, d, u.new_zeros(len(d), 1), size)
        projected, ordinary, *_ = weights(n, k, d, freq, free=arm == "F")
        # For O, centering a constant 0/1 indicator within a type is
        # identically zero. A genuine difference is at least 1/19.
        w = ordinary.masked_fill(ordinary.abs() < 1e-12, 0.) if arm == "O" else projected
    return pool(w, sums, freq.detach())


class ResidualOrdered(JointOrdered):
    def __init__(self, arm, seed=42):
        require(arm in ARMS, "Unknown residual training arm")
        super().__init__("M2", seed)
        self.arm = arm

    def with_residual(self, local, edges, base, arm):
        if arm == "M2":
            return base
        sender = self.message.sender(local.x).tanh()
        r = contrast(local, edges, sender, arm)
        return inject(self.message, local, base, r, scale=GAINS[arm])

    def packet_message(self, batch, local, edges):
        base = super().packet_message(batch, local, edges)
        return self.with_residual(local, edges, base, self.arm)
