"""Frozen H2 single-step residuals with a matched additive path."""
import torch
from torch.nn import functional as F

from xgnid.h2_window_joint import WindowCorrection, local_input


class WindowCorrectionV2(WindowCorrection):
    def packet_vectors(self, delta):
        return F.gelu(self.packet(F.gelu(self.local(local_input(delta)))))

    def window_interaction(self, context, packet):
        return F.gelu(context * packet)

    def residual(self, flow, delta, owners, lengths):
        packet = self.packet_vectors(delta)
        context = F.gelu(self.flow(flow))[owners]
        windows = context + packet
        if self.arm == "A2":
            windows = windows + self.window_interaction(context, packet)
        if len(windows):
            pooled = torch.segment_reduce(windows, "sum", lengths=lengths)
            pooled = pooled / lengths.clamp_min(1)[:, None]
        else:
            pooled = flow.new_zeros((len(flow), 8))
        return self.readout(pooled)
